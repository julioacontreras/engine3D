// engine-imagegen: the editor's built-in image generator (engine/editor/ImageBackend.h,
// LocalBackend). It turns a sketch and a prompt into an image with FLUX.2 Klein image edit
// (the sketch as the reference image), on top of stable-diffusion.cpp. No server, no Python.
//
//   engine-imagegen --diffusion-model <file> --llm <file> --vae <file>
//
// The editor starts it once and keeps it running, so the models stay loaded between images.
// It speaks one JSON object per line.
//
// In (standard input):
//   {"op":"generate","id":N,"sketch":"<png>","output":"<png>","prompt":"...",
//    "width":W,"height":H,"steps":S,"seed":X}
//   {"op":"cancel"}             stops the running generation (it then answers "cancelled")
//   end of input                cancels and exits
// Out (standard output):
//   {"ready":true}              once, when it is listening
//   {"id":N,"stage":"loading"|"sampling"|...,"completed":k,"total":n}
//   {"id":N,"done":true}        the image is at "output"
//   {"id":N,"error":"...","cancelled":bool}
// Log text from stable-diffusion.cpp goes to standard error (warnings and errors only).

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <random>
#include <string>
#include <thread>

#include "json.hpp"
#include "stable-diffusion.h"

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace fs = std::filesystem;
using Json = nlohmann::json;

namespace {

std::mutex g_out_mutex;
void send(const Json& j) {
    const std::string line = j.dump() + "\n";
    std::lock_guard<std::mutex> lock(g_out_mutex);
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fflush(stdout);
}

// The last error stable-diffusion.cpp logged, for a better message than "generation failed".
std::mutex g_log_mutex;
std::string g_last_error;

void log_callback(sd_log_level_t level, const char* text, void*) {
    if (level < SD_LOG_WARN || text == nullptr) return;
    std::fputs(text, stderr);
    if (level == SD_LOG_ERROR) {
        std::lock_guard<std::mutex> lock(g_log_mutex);
        g_last_error = text;
        while (!g_last_error.empty() && (g_last_error.back() == '\n' || g_last_error.back() == ' ')) g_last_error.pop_back();
    }
}

std::atomic<std::int64_t> g_current_id{0};

void progress_callback(const sd_generation_progress_t* p, void*) {
    if (p == nullptr || p->stage == nullptr) return;
    send({{"id", g_current_id.load()}, {"stage", p->stage}, {"completed", p->completed}, {"total", p->total}});
}

struct Request {
    std::int64_t id = 0;
    fs::path sketch, output;
    std::string prompt;
    int width = 1024, height = 1024, steps = 4;
    std::int64_t seed = 0;
};

int round16(int v) { return std::max(16, static_cast<int>(std::lround(v / 16.0)) * 16); }

// Runs one generation on the calling thread. Empty on success, else why not.
std::string generate(sd_ctx_t* ctx, const Request& r) {
    int w = 0, h = 0, channels = 0;
    unsigned char* pixels = stbi_load(r.sketch.string().c_str(), &w, &h, &channels, 3);
    if (pixels == nullptr) return "Could not read the sketch " + r.sketch.string() + ".";
    const std::int64_t shape[] = {3, w, h};
    sd_tensor_t* sketch = sd_tensor_create(SD_TENSOR_U8, 3, shape, pixels, static_cast<std::size_t>(w) * h * 3);
    stbi_image_free(pixels);
    if (sketch == nullptr) return std::string("Could not use the sketch: ") + sd_get_last_error();

    std::int64_t seed = r.seed;
    if (seed <= 0) seed = static_cast<std::int64_t>(std::random_device{}() & 0x7fffffff);

    sd_img_gen_opt_t* opt = sd_img_gen_opt_create();
    const sd_tensor_t* refs[] = {sketch};
    // FLUX.2 Klein (distilled): few steps, no CFG, Euler with its own scheduler.
    const bool ok = sd_opt_set_string(opt, "prompt", r.prompt.c_str()) == SD_STATUS_OK &&
                    sd_opt_set_int(opt, "width", round16(r.width)) == SD_STATUS_OK &&
                    sd_opt_set_int(opt, "height", round16(r.height)) == SD_STATUS_OK &&
                    sd_opt_set_int(opt, "seed", seed) == SD_STATUS_OK &&
                    sd_opt_set_int(opt, "sample.steps", r.steps) == SD_STATUS_OK &&
                    sd_opt_set_string(opt, "sample.method", "euler") == SD_STATUS_OK &&
                    sd_opt_set_float(opt, "sample.guidance.txt_cfg", 1.0) == SD_STATUS_OK &&
                    sd_opt_set_tensors(opt, "ref_images", refs, 1) == SD_STATUS_OK;
    sd_tensor_free(sketch);
    if (!ok) {
        std::string e = std::string("Bad generation settings: ") + sd_get_last_error();
        sd_opt_free(opt);
        return e;
    }

    {
        std::lock_guard<std::mutex> lock(g_log_mutex);
        g_last_error.clear();
    }
    sd_result_t* result = nullptr;
    const sd_status_t status = sd_generate_image(ctx, opt, &result);
    sd_opt_free(opt);
    if (status == SD_STATUS_CANCELLED) return "cancelled";
    if (status != SD_STATUS_OK || result == nullptr || sd_result_get_image_count(result) == 0) {
        std::string e = sd_get_last_error();
        if (e.empty()) {
            std::lock_guard<std::mutex> lock(g_log_mutex);
            e = g_last_error;
        }
        if (status == SD_STATUS_OUT_OF_MEMORY) e = "Not enough memory for the model. " + e;
        if (result != nullptr) sd_result_free(result);
        return e.empty() ? "The image could not be generated." : "The image could not be generated: " + e;
    }

    const sd_tensor_t* image = sd_result_get_image(result, 0);
    const int c = static_cast<int>(sd_tensor_dim(image, 0));
    const int iw = static_cast<int>(sd_tensor_dim(image, 1));
    const int ih = static_cast<int>(sd_tensor_dim(image, 2));
    const fs::path tmp = r.output.string() + ".part";
    std::error_code ec;
    fs::create_directories(r.output.parent_path(), ec);
    const bool written = stbi_write_png(tmp.string().c_str(), iw, ih, c, sd_tensor_data(image), iw * c) != 0;
    sd_result_free(result);
    if (!written) return "Could not write " + r.output.string() + ".";
    fs::rename(tmp, r.output, ec);
    if (ec) return "Could not write " + r.output.string() + ": " + ec.message();
    return {};
}

}  // namespace

int main(int argc, char** argv) {
    std::string diffusion_model, llm, vae;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--diffusion-model") diffusion_model = argv[i + 1];
        else if (a == "--llm") llm = argv[i + 1];
        else if (a == "--vae") vae = argv[i + 1];
    }
    for (const auto& [what, path] : {std::pair<const char*, const std::string&>{"diffusion model", diffusion_model},
                                     {"text encoder", llm},
                                     {"VAE", vae}}) {
        std::error_code ec;
        if (path.empty() || !fs::is_regular_file(path, ec)) {
            send({{"error", std::string("The ") + what + " file was not found: " + (path.empty() ? "(none given)" : path)}});
            return 2;
        }
    }

    sd_set_log_callback(log_callback, nullptr, false);
    sd_ctx_opt_t* copt = sd_ctx_opt_create();
    sd_opt_set_string(copt, "diffusion_model_path", diffusion_model.c_str());
    sd_opt_set_string(copt, "llm_path", llm.c_str());
    sd_opt_set_string(copt, "vae_path", vae.c_str());
    sd_ctx_t* ctx = nullptr;
    const sd_status_t created = sd_ctx_create(copt, &ctx);
    sd_opt_free(copt);
    if (created != SD_STATUS_OK || ctx == nullptr) {
        send({{"error", std::string("Could not set up the models: ") + sd_get_last_error()}});
        return 2;
    }
    sd_progress_options_t popts{};
    popts.console_progress = false;
    sd_ctx_set_progress_callback(ctx, progress_callback, nullptr, &popts);

    std::thread worker;
    std::atomic<bool> busy{false};
    auto finish_worker = [&] {
        if (worker.joinable()) worker.join();
    };

    send({{"ready", true}});
    std::string line;
    while (std::getline(std::cin, line)) {
        Json j = Json::parse(line, nullptr, false);
        if (!j.is_object()) continue;
        const std::string op = j.value("op", "");
        if (op == "cancel") {
            sd_cancel_generation(ctx, SD_CANCEL_ALL);
            continue;
        }
        if (op != "generate") continue;
        Request r;
        r.id = j.value("id", static_cast<std::int64_t>(0));
        if (busy) {
            send({{"id", r.id}, {"error", "Another image is being generated."}, {"cancelled", false}});
            continue;
        }
        finish_worker();
        r.sketch = j.value("sketch", "");
        r.output = j.value("output", "");
        r.prompt = j.value("prompt", "");
        r.width = j.value("width", 1024);
        r.height = j.value("height", 1024);
        r.steps = std::max(1, j.value("steps", 4));
        r.seed = j.value("seed", static_cast<std::int64_t>(0));
        busy = true;
        g_current_id = r.id;
        sd_cancel_generation(ctx, SD_CANCEL_RESET);
        worker = std::thread([ctx, r, &busy] {
            const std::string e = generate(ctx, r);
            if (e.empty()) {
                send({{"id", r.id}, {"done", true}});
            } else {
                send({{"id", r.id}, {"error", e == "cancelled" ? "Cancelled." : e}, {"cancelled", e == "cancelled"}});
            }
            busy = false;
        });
    }
    // The editor closed our input (it quit or unloaded the model): stop and leave.
    sd_cancel_generation(ctx, SD_CANCEL_ALL);
    finish_worker();
    sd_ctx_free(ctx);
    return 0;
}
