#include "editor/ImageBackend.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <optional>
#include <random>
#include <sstream>

#include <nlohmann/json.hpp>

#include "platform/FileSystem.h"

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace engine::editor {
namespace fs = std::filesystem;
namespace {

using Json = nlohmann::json;

std::string trim(const std::string& s) {
    const std::size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return {};
    const std::size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

// A key safe to put into a curl config line: printable, no quotes, backslashes or spaces.
bool plausible_key(const std::string& key) {
    if (key.size() < 8 || key.size() > 512) return false;
    for (char c : key) {
        const auto u = static_cast<unsigned char>(c);
        if (u <= 32 || u >= 127 || c == '"' || c == '\\') return false;
    }
    return true;
}

// A file name inside a curl -F value: quoted, with quotes and backslashes escaped.
std::string quoted(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out + "\"";
}

std::string read_text(const fs::path& p, std::size_t limit = 64 * 1024) {
    std::ifstream f(p, std::ios::binary);
    std::string s;
    if (!f) return s;
    s.resize(limit);
    f.read(s.data(), static_cast<std::streamsize>(limit));
    s.resize(static_cast<std::size_t>(f.gcount()));
    return s;
}

fs::path home_dir() {
    const char* home = std::getenv("HOME");
#if defined(_WIN32)
    if (home == nullptr) home = std::getenv("USERPROFILE");
#endif
    return home == nullptr ? fs::path{} : fs::path(home);
}

int process_id() {
#if defined(_WIN32)
    return 0;
#else
    return static_cast<int>(::getpid());
#endif
}

std::string json_string(const Json& j, const char* key) {
    return j.is_object() && j.contains(key) && j[key].is_string() ? j[key].get<std::string>() : std::string{};
}

}  // namespace

// ---- curl ----------------------------------------------------------------------------------------

CurlOutcome parse_curl_output(const std::string& output) {
    CurlOutcome o;
    std::istringstream in(output);
    std::vector<std::string> lines;
    for (std::string line; std::getline(in, line);) {
        line = trim(line);
        if (!line.empty()) lines.push_back(line);
    }
    // The status is the last line (the -w text); the lines before it are curl's own messages.
    if (!lines.empty() && lines.back().size() == 3 && std::all_of(lines.back().begin(), lines.back().end(), [](char ch) {
            return std::isdigit(static_cast<unsigned char>(ch)) != 0;
        })) {
        o.status = std::stoi(lines.back());
        lines.pop_back();
    }
    for (const std::string& l : lines) {
        if (!o.message.empty()) o.message += " ";
        o.message += l;
    }
    return o;
}

std::string describe_curl_failure(const std::string& msg, const std::string& service) {
    if (msg.find("(7)") != std::string::npos || msg.find("(6)") != std::string::npos) return "Could not reach " + service + ".";
    if (msg.find("(28)") != std::string::npos) return service + " did not answer in time.";
    if (msg.empty()) return "The request to " + service + " failed (no answer).";
    return "The request to " + service + " failed: " + msg;
}

CurlRunner::Reply CurlRunner::run(const std::vector<std::string>& args, const std::string& secrets, const fs::path& body_file,
                                  int timeout_seconds, bool even_if_cancelled) {
    Reply reply;
    if (cancelled_ && !even_if_cancelled) {
        reply.message = "cancelled";
        return reply;
    }
    std::error_code ec;
    fs::create_directories(temp_dir_, ec);
    const int n = counter_++;
    const fs::path body = body_file.empty() ? temp_dir_ / ("curl-body-" + std::to_string(n) + ".tmp") : body_file;
    fs::remove(body, ec);  // a stale file must not pass for this answer

    Process::Config cfg;
    cfg.args = {curl_.string(), "-sS", "--max-time", std::to_string(std::max(timeout_seconds, 1))};
    fs::path secrets_file;
    if (!secrets.empty()) {
        // A temporary file readable only by this user, outside the game folder, removed below.
        secrets_file = fs::temp_directory_path(ec) /
                       ("engine-sketch-" + std::to_string(process_id()) + "-" + std::to_string(n) + ".cfg");
        { std::ofstream create(secrets_file, std::ios::trunc); }
        fs::permissions(secrets_file, fs::perms::owner_read | fs::perms::owner_write, fs::perm_options::replace, ec);
        std::ofstream out(secrets_file, std::ios::trunc);
        out << secrets;
        if (!out) {
            fs::remove(secrets_file, ec);
            reply.message = "Could not write the request's temporary file.";
            return reply;
        }
        out.close();
        cfg.args.push_back("-K");
        cfg.args.push_back(secrets_file.string());
    }
    cfg.args.insert(cfg.args.end(), args.begin(), args.end());
    cfg.args.push_back("-o");
    cfg.args.push_back(body.string());
    cfg.args.push_back("-w");
    cfg.args.push_back("\n%{http_code}\n");
    cfg.merge_stderr = true;

    Process process;
    std::string err;
    if (!process.start(cfg, err)) {
        if (!secrets_file.empty()) fs::remove(secrets_file, ec);
        reply.message = "Could not start curl: " + err;
        return reply;
    }
    {
        std::lock_guard lock(mutex_);
        current_ = &process;
        if (cancelled_ && !even_if_cancelled) process.kill(true);
    }
    std::string out;
    char buffer[4096];
    for (;;) {
        const std::size_t got = process.read(buffer, sizeof(buffer));
        if (got == 0) break;
        out.append(buffer, got);
    }
    for (int i = 0; i < 100 && process.running(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    {
        std::lock_guard lock(mutex_);
        current_ = nullptr;
    }
    process.destroy();
    if (!secrets_file.empty()) fs::remove(secrets_file, ec);

    const CurlOutcome o = parse_curl_output(out);
    reply.status = o.status;
    reply.message = o.message;
    if (body_file.empty()) {
        reply.body = read_text(body, 1024 * 1024);
        fs::remove(body, ec);
    }
    return reply;
}

void CurlRunner::cancel() {
    cancelled_ = true;
    std::lock_guard lock(mutex_);
    if (current_ != nullptr) current_->kill(true);
}

bool CurlRunner::wait(int ms) const {
    for (int t = 0; t < ms; t += 20) {
        if (cancelled_) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return !cancelled_;
}

void JobContext::report(std::string stage, int completed, int total) {
    std::lock_guard lock(mutex_);
    progress_ = {std::move(stage), completed, total};
}

GenerationProgress JobContext::progress() const {
    std::lock_guard lock(mutex_);
    return progress_;
}

// ---- ComfyUI ---------------------------------------------------------------------------------------

fs::path comfy_settings_file() {
    const fs::path home = home_dir();
    return home.empty() ? fs::path{} : home / ".config" / "engine" / "comfyui.json";
}

ComfySettings load_comfy_settings() {
    ComfySettings s;
    const fs::path file = comfy_settings_file();
    if (!file.empty()) {
        const Json j = Json::parse(read_text(file), nullptr, false);
        if (j.is_object()) {
            if (std::string v = json_string(j, "url"); !v.empty()) s.url = v;
            if (std::string v = json_string(j, "unet"); !v.empty()) s.unet = v;
            if (std::string v = json_string(j, "clip"); !v.empty()) s.clip = v;
            if (std::string v = json_string(j, "vae"); !v.empty()) s.vae = v;
            if (j.contains("steps") && j["steps"].is_number_integer()) s.steps = std::clamp(j["steps"].get<int>(), 1, 50);
        }
    }
    if (const char* env = std::getenv("ENGINE_COMFYUI_URL"); env != nullptr && *env != '\0') s.url = trim(env);
    while (!s.url.empty() && s.url.back() == '/') s.url.pop_back();
    return s;
}

std::string sketch_edit_prompt(const std::string& prompt, float influence) {
    std::string p = trim(prompt);
    std::string t = "Turn this rough black line sketch into a finished, fully rendered image";
    t += p.empty() ? "." : ": " + p + (p.back() == '.' ? "" : ".");
    if (influence >= 0.7f) {
        t += " Keep exactly the same shapes, proportions, viewpoint and composition as the sketch.";
    } else if (influence >= 0.4f) {
        t += " Follow the sketch's composition and main shapes.";
    } else {
        t += " Use the sketch loosely, as a rough idea of the composition.";
    }
    t += " No sketch lines or pencil strokes in the result.";
    return t;
}

std::string comfy_sketch_workflow(const ComfySettings& s, const std::string& image_name, const std::string& prompt,
                                  std::uint32_t width, std::uint32_t height, std::uint64_t seed) {
    const double megapixels = std::clamp(static_cast<double>(width) * height / 1.0e6, 0.25, 4.0);
    auto node = [](const char* type, Json inputs, const char* title) {
        return Json{{"class_type", type}, {"inputs", std::move(inputs)}, {"_meta", {{"title", title}}}};
    };
    auto link = [](const char* id, int slot) { return Json::array({id, slot}); };
    Json w = Json::object();
    w["1"] = node("LoadImage", {{"image", image_name}}, "Load sketch");
    w["2"] = node("UNETLoader", {{"unet_name", s.unet}, {"weight_dtype", "default"}}, "Load diffusion model");
    w["3"] = node("CLIPLoader", {{"clip_name", s.clip}, {"type", "flux2"}, {"device", "default"}}, "Load text encoder");
    w["4"] = node("VAELoader", {{"vae_name", s.vae}}, "Load VAE");
    w["5"] = node("ImageScaleToTotalPixels",
                  {{"image", link("1", 0)}, {"upscale_method", "lanczos"}, {"megapixels", megapixels}, {"resolution_steps", 1}},
                  "Scale sketch to the output size");
    w["6"] = node("GetImageSize", {{"image", link("5", 0)}}, "Output size");
    w["7"] = node("CLIPTextEncode", {{"clip", link("3", 0)}, {"text", prompt}}, "Prompt");
    w["8"] = node("ConditioningZeroOut", {{"conditioning", link("7", 0)}}, "Empty negative");
    w["9"] = node("VAEEncode", {{"pixels", link("5", 0)}, {"vae", link("4", 0)}}, "Encode sketch");
    w["10"] = node("ReferenceLatent", {{"conditioning", link("7", 0)}, {"latent", link("9", 0)}}, "Sketch as reference (positive)");
    w["11"] = node("ReferenceLatent", {{"conditioning", link("8", 0)}, {"latent", link("9", 0)}}, "Sketch as reference (negative)");
    w["12"] = node("EmptyFlux2LatentImage", {{"width", link("6", 0)}, {"height", link("6", 1)}, {"batch_size", 1}}, "Empty latent");
    w["13"] = node("Flux2Scheduler", {{"steps", s.steps}, {"width", link("6", 0)}, {"height", link("6", 1)}}, "Scheduler");
    w["14"] = node("KSamplerSelect", {{"sampler_name", "euler"}}, "Sampler");
    w["15"] = node("RandomNoise", {{"noise_seed", seed}}, "Seed");
    w["16"] = node("CFGGuider", {{"model", link("2", 0)}, {"positive", link("10", 0)}, {"negative", link("11", 0)}, {"cfg", 1.0}},
                   "Guider");
    w["17"] = node("SamplerCustomAdvanced",
                   {{"noise", link("15", 0)}, {"guider", link("16", 0)}, {"sampler", link("14", 0)}, {"sigmas", link("13", 0)},
                    {"latent_image", link("12", 0)}},
                   "Generate");
    w["18"] = node("VAEDecode", {{"samples", link("17", 0)}, {"vae", link("4", 0)}}, "Decode");
    w[kComfyOutputNode] = node("SaveImage", {{"images", link("18", 0)}, {"filename_prefix", "engine-sketch"}}, "Save result");
    return w.dump();
}

std::string comfy_parse_upload(const std::string& body) {
    const Json j = Json::parse(body, nullptr, false);
    const std::string name = json_string(j, "name");
    if (name.empty()) return {};
    const std::string sub = json_string(j, "subfolder");
    return sub.empty() ? name : sub + "/" + name;
}

std::string comfy_parse_prompt(const std::string& body, std::string& error) {
    const Json j = Json::parse(body, nullptr, false);
    if (std::string id = json_string(j, "prompt_id"); !id.empty()) return id;
    // {"error": {"message", "details"}, "node_errors": {"5": {"errors": [{"message", "details"}], "class_type"}}}
    std::string msg;
    if (j.is_object() && j.contains("error") && j["error"].is_object()) {
        msg = json_string(j["error"], "message");
        const std::string details = json_string(j["error"], "details");
        if (!details.empty()) msg += (msg.empty() ? "" : ": ") + details;
    }
    if (j.is_object() && j.contains("node_errors") && j["node_errors"].is_object()) {
        for (const auto& [id, ne] : j["node_errors"].items()) {
            if (!ne.is_object() || !ne.contains("errors") || !ne["errors"].is_array()) continue;
            for (const Json& e : ne["errors"]) {
                std::string d = json_string(e, "details");
                if (d.empty()) d = json_string(e, "message");
                if (d.empty()) continue;
                msg += (msg.empty() ? "" : " ") + std::string("[") + json_string(ne, "class_type") + "] " + d;
                break;
            }
        }
    }
    error = msg.empty() ? "ComfyUI did not accept the workflow." : "ComfyUI did not accept the workflow: " + msg;
    return {};
}

ComfyHistory comfy_parse_history(const std::string& body, const std::string& prompt_id, std::string& filename, std::string& subfolder,
                                 std::string& type, std::string& error) {
    const Json j = Json::parse(body, nullptr, false);
    if (!j.is_object() || !j.contains(prompt_id) || !j[prompt_id].is_object()) return ComfyHistory::Pending;
    const Json& h = j[prompt_id];
    if (h.contains("status") && h["status"].is_object()) {
        const Json& st = h["status"];
        if (json_string(st, "status_str") == "error") {
            std::string msg;
            if (st.contains("messages") && st["messages"].is_array()) {
                for (const Json& m : st["messages"]) {
                    if (m.is_array() && m.size() == 2 && m[0] == "execution_error" && m[1].is_object()) {
                        msg = json_string(m[1], "exception_message");
                        const std::string node = json_string(m[1], "node_type");
                        if (!node.empty()) msg = "[" + node + "] " + msg;
                    }
                }
            }
            error = "ComfyUI could not make the image" + (msg.empty() ? std::string(".") : ": " + trim(msg));
            return ComfyHistory::Failed;
        }
        if (st.contains("completed") && st["completed"].is_boolean() && !st["completed"].get<bool>()) return ComfyHistory::Pending;
    }
    if (h.contains("outputs") && h["outputs"].is_object()) {
        const Json& outs = h["outputs"];
        // Our SaveImage node first; any image output otherwise.
        std::vector<const Json*> candidates;
        if (outs.contains(kComfyOutputNode)) candidates.push_back(&outs[kComfyOutputNode]);
        for (const auto& [id, o] : outs.items()) candidates.push_back(&o);
        for (const Json* o : candidates) {
            if (!o->is_object() || !o->contains("images") || !(*o)["images"].is_array() || (*o)["images"].empty()) continue;
            const Json& img = (*o)["images"][0];
            filename = json_string(img, "filename");
            if (filename.empty()) continue;
            subfolder = json_string(img, "subfolder");
            type = json_string(img, "type");
            if (type.empty()) type = "output";
            return ComfyHistory::Ready;
        }
    }
    error = "ComfyUI finished without an image.";
    return ComfyHistory::Failed;
}

std::string ComfyBackend::generate(const SketchRequest& r, JobContext& job) const {
    CurlRunner& curl = job.curl;
    const ComfySettings s = fixed_ ? settings_ : load_comfy_settings();
    const std::string service = "ComfyUI at " + s.url;
    const std::string not_running = "ComfyUI is not running (" + s.url + "). Start it with: comfy launch --background";
    auto failure = [&](const CurlRunner::Reply& reply) {
        if (reply.status == 0) {
            if (reply.message.find("(7)") != std::string::npos) return not_running;
            return describe_curl_failure(reply.message, service);
        }
        const std::string body = trim(reply.body);
        return "ComfyUI answered " + std::to_string(reply.status) + (body.empty() || body.size() > 300 ? "." : ": " + body);
    };

    // 1. The sketch into ComfyUI's input folder.
    CurlRunner::Reply up = curl.run({"-X", "POST", s.url + "/upload/image", "-F",
                                     "image=@" + quoted(r.sketch_png.string()) + ";type=image/png;filename=engine-sketch.png",
                                     "--form-string", "overwrite=true"},
                                    {}, {}, 30);
    if (curl.cancelled()) return "cancelled";
    if (up.status != 200) return failure(up);
    const std::string image = comfy_parse_upload(up.body);
    if (image.empty()) return "ComfyUI did not take the sketch.";

    // 2. The workflow into the queue.
    std::uint64_t seed = r.seed;
    if (seed == 0) seed = std::random_device{}() & 0xFFFFFFFFFFFFull;
    const std::string workflow = comfy_sketch_workflow(s, image, sketch_edit_prompt(r.prompt, r.influence), r.width, r.height, seed);
    const fs::path payload = r.output.parent_path() / "comfy-prompt.json";
    {
        std::ofstream out(payload, std::ios::trunc);
        out << "{\"client_id\":\"engine-editor\",\"prompt\":" << workflow << "}";
    }
    CurlRunner::Reply queued = curl.run({"-X", "POST", s.url + "/prompt", "-H", "Content-Type: application/json", "--data-binary",
                                         "@" + payload.string()},
                                        {}, {}, 30);
    if (curl.cancelled()) return "cancelled";
    if (queued.status == 0) return failure(queued);
    std::string error;
    const std::string id = comfy_parse_prompt(queued.body, error);
    if (id.empty()) return error;

    // 3. Wait for it (the first image also loads the models: about a minute).
    auto stop_on_server = [&] {
        const std::string body = "{\"prompt_id\":\"" + id + "\"}";
        curl.run({"-X", "POST", s.url + "/interrupt", "-H", "Content-Type: application/json", "--data-raw", body}, {}, {}, 3, true);
        curl.run({"-X", "POST", s.url + "/queue", "-H", "Content-Type: application/json", "--data-raw",
                  "{\"delete\":[\"" + id + "\"]}"},
                 {}, {}, 3, true);
    };
    std::string filename, subfolder, type;
    const auto started = std::chrono::steady_clock::now();
    for (;;) {
        if (!curl.wait(poll_ms)) {
            stop_on_server();
            return "cancelled";
        }
        CurlRunner::Reply h = curl.run({s.url + "/history/" + id}, {}, {}, 15);
        if (curl.cancelled()) {
            stop_on_server();
            return "cancelled";
        }
        if (h.status == 0) return failure(h);
        const ComfyHistory state = comfy_parse_history(h.body, id, filename, subfolder, type, error);
        if (state == ComfyHistory::Failed) return error;
        if (state == ComfyHistory::Ready) break;
        if (std::chrono::steady_clock::now() - started > std::chrono::seconds(timeout_seconds)) {
            stop_on_server();
            return "ComfyUI took too long (over " + std::to_string(timeout_seconds / 60) + " min).";
        }
    }

    // 4. The image.
    CurlRunner::Reply got = curl.run({"-G", s.url + "/view", "--data-urlencode", "filename=" + filename, "--data-urlencode",
                                      "subfolder=" + subfolder, "--data-urlencode", "type=" + type},
                                     {}, r.output, 60);
    if (curl.cancelled()) return "cancelled";
    if (got.status != 200) {
        std::error_code ec;
        fs::remove(r.output, ec);
        return failure(got);
    }
    return {};
}

// ---- Built in (local) ------------------------------------------------------------------------------

namespace {

// The running engine-imagegen, one for the editor: every LocalBackend uses it, so the models stay
// loaded between generations and Sketch windows. A reader thread collects its output lines.
class ImageWorker {
public:
    static ImageWorker& shared() {
        static ImageWorker worker;
        return worker;
    }
    ~ImageWorker() { stop(); }

    // Starts the program with `command` unless it already runs with it (else restarts it), and
    // waits for its {"ready"} line. Empty on success, else why not.
    std::string ensure(const std::vector<std::string>& command, const JobContext& job, int ready_seconds) {
        {
            std::lock_guard lock(mutex_);
            if (process_ && !closed_ && command == command_) return {};
        }
        stop();
        auto process = std::make_unique<Process>();
        Process::Config cfg;
        cfg.args = command;
        cfg.merge_stderr = false;  // its log text; errors come as JSON lines
        std::string err;
        if (!process->start(cfg, err)) return "Could not start the image generator: " + err;
        {
            std::lock_guard lock(mutex_);
            process_ = std::move(process);
            command_ = command;
            closed_ = false;
            lines_.clear();
            reader_ = std::thread([this, p = process_.get()] { read_loop(p); });
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(ready_seconds);
        while (std::chrono::steady_clock::now() < deadline && !job.cancelled()) {
            bool closed = false;
            const std::optional<std::string> line = next(100, closed);
            if (line) {
                const Json j = Json::parse(*line, nullptr, false);
                if (j.is_object() && j.value("ready", false)) return {};
                if (j.is_object() && j.contains("error") && j["error"].is_string()) {
                    stop();
                    return j["error"].get<std::string>();
                }
            } else if (closed) {
                stop();
                return "The image generator stopped while starting.";
            }
        }
        stop();
        return job.cancelled() ? "cancelled" : "The image generator did not start.";
    }

    bool send(const std::string& line) {
        std::lock_guard lock(mutex_);
        return process_ && !closed_ && process_->write(line + "\n");
    }

    // The next line within `ms`; none on timeout. `closed`: the program has exited and every
    // line has been taken.
    std::optional<std::string> next(int ms, bool& closed) {
        std::unique_lock lock(mutex_);
        cv_.wait_for(lock, std::chrono::milliseconds(ms), [this] { return !lines_.empty() || closed_; });
        closed = lines_.empty() && closed_;
        if (lines_.empty()) return std::nullopt;
        std::string line = std::move(lines_.front());
        lines_.pop_front();
        return line;
    }

    bool running() {
        std::lock_guard lock(mutex_);
        return process_ && !closed_;
    }

    // Ends the program (its models leave memory).
    void stop() {
        std::unique_ptr<Process> process;
        std::thread reader;
        {
            std::lock_guard lock(mutex_);
            process = std::move(process_);
            reader = std::move(reader_);
            command_.clear();
        }
        if (process) process->kill(true);
        if (reader.joinable()) reader.join();
        if (process) process->destroy();
        std::lock_guard lock(mutex_);
        closed_ = true;
        lines_.clear();
    }

private:
    ImageWorker() = default;

    void read_loop(Process* p) {
        std::string pending;
        char buffer[4096];
        for (;;) {
            const std::size_t got = p->read(buffer, sizeof(buffer));
            if (got == 0) break;
            pending.append(buffer, got);
            std::size_t nl;
            while ((nl = pending.find('\n')) != std::string::npos) {
                std::string line = trim(pending.substr(0, nl));
                pending.erase(0, nl + 1);
                if (line.empty()) continue;
                std::lock_guard lock(mutex_);
                lines_.push_back(std::move(line));
                cv_.notify_all();
            }
        }
        std::lock_guard lock(mutex_);
        closed_ = true;
        cv_.notify_all();
    }

    std::mutex mutex_;
    std::condition_variable cv_;
    std::unique_ptr<Process> process_;
    std::thread reader_;
    std::vector<std::string> command_;
    std::deque<std::string> lines_;
    bool closed_ = true;
};

// One generation at a time through the shared program.
std::mutex g_local_generation;
std::atomic<std::int64_t> g_local_next_id{1};
// A cancelled request the program may still be finishing (cancel does not wait for it, so the
// UI never blocks for a sampling step): the next generation first waits for its last answer.
// Guarded by g_local_generation.
std::int64_t g_abandoned_id = 0;
fs::path g_abandoned_output;

bool is_answer_to(const Json& j, std::int64_t id) {
    return j.is_object() && j.contains("id") && j["id"].is_number_integer() && j["id"].get<std::int64_t>() == id &&
           (j.contains("done") || j.contains("error"));
}

fs::path model_path(const fs::path& p) { return p.has_parent_path() ? p : local_models_dir() / p; }

}  // namespace

fs::path local_settings_file() {
    const fs::path home = home_dir();
    return home.empty() ? fs::path{} : home / ".config" / "engine" / "imagegen.json";
}

fs::path local_models_dir() {
    const fs::path home = home_dir();
    return home.empty() ? fs::path{} : home / ".local" / "share" / "engine" / "models";
}

LocalSettings load_local_settings() {
    LocalSettings s;
    const fs::path file = local_settings_file();
    if (file.empty()) return s;
    const Json j = Json::parse(read_text(file), nullptr, false);
    if (!j.is_object()) return s;
    auto path = [&](const char* key, fs::path& out) {
        std::string v = trim(json_string(j, key));
        if (v.empty()) return;
        if (v.rfind("~/", 0) == 0) v = (home_dir() / v.substr(2)).string();
        out = v;
    };
    path("program", s.program);
    path("diffusion_model", s.diffusion_model);
    path("text_encoder", s.text_encoder);
    path("vae", s.vae);
    if (j.contains("steps") && j["steps"].is_number_integer()) s.steps = std::clamp(j["steps"].get<int>(), 1, 50);
    return s;
}

fs::path local_program(const LocalSettings& s) {
    if (!s.program.empty()) return s.program;
#if defined(_WIN32)
    const char* name = "engine-imagegen.exe";
#else
    const char* name = "engine-imagegen";
#endif
    std::error_code ec;
    const fs::path next_to_editor = engine::fs::executable_directory() / name;
    if (fs::is_regular_file(next_to_editor, ec)) return next_to_editor;
    return find_executable(name);
}

std::vector<std::string> local_worker_command(const LocalSettings& s) {
    return {local_program(s).string(),
            "--diffusion-model", model_path(s.diffusion_model).string(),
            "--llm", model_path(s.text_encoder).string(),
            "--vae", model_path(s.vae).string()};
}

std::string local_generate_line(std::int64_t id, const SketchRequest& r, int steps, std::uint64_t seed) {
    return Json{{"op", "generate"},
                {"id", id},
                {"sketch", r.sketch_png.string()},
                {"output", r.output.string()},
                {"prompt", sketch_edit_prompt(r.prompt, r.influence)},
                {"width", r.width},
                {"height", r.height},
                {"steps", steps},
                {"seed", seed}}
        .dump();
}

LocalSettings LocalBackend::settings() const { return fixed_ ? settings_ : load_local_settings(); }

std::string LocalBackend::setup_problem() const {
    const LocalSettings s = settings();
    std::error_code ec;
    const fs::path program = local_program(s);
    if (program.empty() || !fs::is_regular_file(program, ec)) {
        return "The built-in generator (engine-imagegen) was not built: configure with -DENGINE_IMAGEGEN=ON.";
    }
    for (const auto& [what, file] : {std::pair<const char*, fs::path>{"diffusion model", s.diffusion_model},
                                     {"text encoder", s.text_encoder},
                                     {"VAE", s.vae}}) {
        const fs::path p = model_path(file);
        if (!fs::is_regular_file(p, ec)) {
            return std::string("The ") + what + " " + p.filename().string() + " is missing: put it in " +
                   (file.has_parent_path() ? p.parent_path() : local_models_dir()).string() + ", or name it in " +
                   local_settings_file().string() + ".";
        }
    }
    return {};
}

bool LocalBackend::model_loaded() const { return ImageWorker::shared().running(); }

void LocalBackend::unload_model() const {
    // Not while a generation runs (it holds the lock and would see the program vanish).
    std::unique_lock lock(g_local_generation, std::try_to_lock);
    if (!lock.owns_lock()) return;
    ImageWorker::shared().stop();
    g_abandoned_id = 0;
}

std::string LocalBackend::generate(const SketchRequest& r, JobContext& job) const {
    std::unique_lock lock(g_local_generation, std::try_to_lock);
    if (!lock.owns_lock()) return "Another image is being generated.";
    const LocalSettings s = settings();
    ImageWorker& worker = ImageWorker::shared();

    job.report("starting", 0, 0);
    if (g_abandoned_id != 0) {
        // The last cancelled request ends within a sampling step; past a minute, start over.
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        bool finished = false;
        while (!finished && std::chrono::steady_clock::now() < until && !job.cancelled()) {
            bool closed = false;
            const std::optional<std::string> line = worker.next(100, closed);
            if (closed) break;
            finished = line && is_answer_to(Json::parse(*line, nullptr, false), g_abandoned_id);
        }
        if (job.cancelled()) return "cancelled";
        if (!finished) worker.stop();
        std::error_code ec;
        fs::remove(g_abandoned_output, ec);  // it may have finished after all
        g_abandoned_id = 0;
    }
    if (std::string e = worker.ensure(local_worker_command(s), job, 60); !e.empty()) return e;

    std::uint64_t seed = r.seed;
    if (seed == 0) seed = std::random_device{}() & 0x7FFFFFFFull;
    const std::int64_t id = g_local_next_id++;
    if (!worker.send(local_generate_line(id, r, s.steps, seed))) {
        worker.stop();
        return "The image generator stopped.";
    }

    auto last_word = std::chrono::steady_clock::now();
    for (;;) {
        if (job.cancelled()) {
            // Tell it to stop and leave without waiting; the next generation collects its answer.
            worker.send(R"({"op":"cancel"})");
            g_abandoned_id = id;
            g_abandoned_output = r.output;
            return "cancelled";
        }
        bool closed = false;
        const std::optional<std::string> line = worker.next(100, closed);
        if (closed) {
            worker.stop();
            return "The image generator stopped unexpectedly (out of memory?).";
        }
        if (!line) {
            if (std::chrono::steady_clock::now() - last_word > std::chrono::seconds(silence_timeout_seconds)) {
                worker.stop();  // stuck: the next generation starts it again
                return "The image generator stopped answering.";
            }
            continue;
        }
        last_word = std::chrono::steady_clock::now();
        const Json j = Json::parse(*line, nullptr, false);
        if (!j.is_object() || !j.contains("id") || !j["id"].is_number_integer() || j["id"].get<std::int64_t>() != id) continue;
        if (j.value("done", false)) return {};
        if (j.contains("error")) {
            if (j.value("cancelled", false)) return "cancelled";
            return j["error"].is_string() ? j["error"].get<std::string>() : std::string("The image could not be generated.");
        }
        if (j.contains("stage") && j["stage"].is_string()) {
            const int completed = j.contains("completed") && j["completed"].is_number_integer() ? j["completed"].get<int>() : 0;
            const int total = j.contains("total") && j["total"].is_number_integer() ? j["total"].get<int>() : 0;
            job.report(j["stage"].get<std::string>(), completed, total);
        }
    }
}

// ---- Stability AI ----------------------------------------------------------------------------------

fs::path StabilityBackend::key_file() {
    const fs::path home = home_dir();
    return home.empty() ? fs::path{} : home / ".config" / "engine" / "stability-api-key";
}

std::string StabilityBackend::api_key() const {
    if (!key_.empty()) return key_;
    if (const char* env = std::getenv("STABILITY_API_KEY"); env != nullptr && *env != '\0') return trim(env);
    const fs::path f = key_file();
    return f.empty() ? std::string{} : trim(read_text(f, 1024));
}

std::string StabilityBackend::setup_problem() const {
    const std::string key = api_key();
    if (key.empty()) {
        return "No Stability AI key: set STABILITY_API_KEY, or write the key into " + key_file().string() + ".";
    }
    if (!plausible_key(key)) return "The Stability AI key looks wrong (spaces, quotes or the wrong length).";
    return {};
}

CurlCommand StabilityBackend::command(const SketchRequest& r) const {
    CurlCommand c;
    char strength[16];
    std::snprintf(strength, sizeof(strength), "%.2f", std::clamp(r.influence, 0.0f, 1.0f));
    c.args = {"-X", "POST",
              "https://api.stability.ai/v2beta/stable-image/control/sketch",
              "-H", "Accept: image/*",
              "-F", "image=@" + quoted(r.sketch_png.string()) + ";type=image/png",
              // --form-string: the prompt is sent as is (with -F a leading @ or < would read a file).
              "--form-string", "prompt=" + r.prompt,
              "--form-string", std::string("control_strength=") + strength,
              "--form-string", "output_format=png"};
    c.secrets = "header = \"Authorization: Bearer " + api_key() + "\"\n";
    return c;
}

std::string StabilityBackend::generate(const SketchRequest& r, JobContext& job) const {
    CurlRunner& curl = job.curl;
    const CurlCommand c = command(r);
    const CurlRunner::Reply reply = curl.run(c.args, c.secrets, r.output, 180);
    if (curl.cancelled()) return "cancelled";
    std::error_code ec;
    if (reply.status == 0) return describe_curl_failure(reply.message, "Stability AI");
    if (reply.status < 200 || reply.status >= 300) {
        const std::string body = read_text(r.output);
        fs::remove(r.output, ec);
        return describe_error(reply.status, body);
    }
    if (!fs::is_regular_file(r.output, ec) || fs::file_size(r.output, ec) == 0) return "Stability AI answered without an image.";
    return {};
}

std::string StabilityBackend::describe_error(int status, const std::string& body) const {
    // Errors come as JSON: {"name": "...", "errors": ["..."]} (older ones: {"message": "..."}).
    const Json j = Json::parse(body, nullptr, false);
    std::string detail;
    if (j.is_object()) {
        if (j.contains("errors") && j["errors"].is_array()) {
            for (const auto& e : j["errors"]) {
                if (!e.is_string()) continue;
                if (!detail.empty()) detail += " ";
                detail += e.get<std::string>();
            }
        }
        if (detail.empty()) detail = json_string(j, "message");
        if (detail.empty()) detail = json_string(j, "name");
    }
    std::string what;
    switch (status) {
        case 401: what = "Stability AI refused the API key"; break;
        case 402: what = "The Stability AI account has no credits left"; break;
        case 403: what = "Stability AI refused the request (content moderation)"; break;
        case 413: what = "The sketch is too large for Stability AI"; break;
        case 429: what = "Too many requests to Stability AI: wait a moment"; break;
        default: what = "Stability AI answered " + std::to_string(status); break;
    }
    if (detail.empty()) return what + ".";
    detail = trim(detail);
    if (detail.back() != '.' && detail.back() != '!' && detail.back() != '?') detail += '.';
    return what + ": " + detail;
}

std::vector<std::shared_ptr<ImageBackend>> make_image_backends() {
    return {std::make_shared<LocalBackend>(), std::make_shared<ComfyBackend>(), std::make_shared<StabilityBackend>()};
}

// ---- The job ---------------------------------------------------------------------------------------

bool GenerationJob::start(std::shared_ptr<const ImageBackend> backend, const SketchRequest& request, const fs::path& curl) {
    cancel();
    state_ = State::Idle;
    error_.clear();
    request_ = request;
    backend_ = std::move(backend);
    if (!backend_) {
        error_ = "No image generator.";
        state_ = State::Failed;
        return false;
    }
    if (std::string problem = backend_->setup_problem(); !problem.empty()) {
        error_ = std::move(problem);
        state_ = State::Failed;
        return false;
    }
    const fs::path program = curl.empty() && backend_->uses_curl() ? find_executable("curl") : curl;
    if (program.empty() && backend_->uses_curl()) {
        error_ = "curl was not found (it is needed to reach the image generator).";
        state_ = State::Failed;
        return false;
    }
    std::error_code ec;
    fs::create_directories(request.output.parent_path(), ec);
    fs::remove(request.output, ec);  // a stale image must not pass for this one's

    runner_ = std::make_unique<CurlRunner>(program, request.output.parent_path());
    context_ = std::make_unique<JobContext>(*runner_);
    finished_ = false;
    result_.clear();
    state_ = State::Running;
    worker_ = std::thread([this, backend = backend_, context = context_.get(), req = request_] {
        std::string r;
        try {
            r = backend->generate(req, *context);
        } catch (const std::exception& e) {
            r = std::string("Generation failed: ") + e.what();
        }
        result_ = std::move(r);
        finished_ = true;
    });
    return true;
}

GenerationJob::State GenerationJob::poll() {
    if (state_ != State::Running || !finished_) return state_;
    if (worker_.joinable()) worker_.join();
    std::error_code ec;
    if (runner_ && runner_->cancelled()) {
        state_ = State::Cancelled;
    } else if (!result_.empty()) {
        error_ = result_;
        fs::remove(request_.output, ec);
        state_ = State::Failed;
    } else if (!fs::is_regular_file(request_.output, ec) || fs::file_size(request_.output, ec) == 0) {
        error_ = "The image generator answered without an image.";
        state_ = State::Failed;
    } else {
        state_ = State::Done;
    }
    context_.reset();
    runner_.reset();
    return state_;
}

GenerationProgress GenerationJob::progress() const {
    if (state_ != State::Running || !context_) return {};
    return context_->progress();
}

void GenerationJob::cancel() {
    if (runner_) runner_->cancel();
    if (worker_.joinable()) worker_.join();
    if (state_ == State::Running) {
        state_ = State::Cancelled;
        std::error_code ec;
        fs::remove(request_.output, ec);
    }
    context_.reset();
    runner_.reset();
}

}  // namespace engine::editor
