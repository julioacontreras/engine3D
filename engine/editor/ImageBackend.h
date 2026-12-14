#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "platform/Process.h"

// Image generation for the Sketch window (docs/sketch.md): a sketch PNG and a prompt go to an
// image generator, which sends back an image. Requests are `curl` child processes run on the
// job's own thread, so nothing blocks the frame loop and "Cancel" just ends the process. No HTTP
// library: curl ships with macOS, Windows 10+ and Linux.
//
// Providers are ImageBackend implementations; the window only sees the interface:
// - ComfyBackend: a ComfyUI running on this computer (free, no account), FLUX.2 Klein image edit.
// - StabilityBackend: Stability AI's hosted "control/sketch" (paid credits, an API key).
namespace engine::editor {

struct SketchRequest {
    std::filesystem::path sketch_png;  // black lines on white, at the output size
    std::filesystem::path output;      // where the generated image goes (its folder holds temporary files)
    std::string prompt;                // what the user wrote, with the style appended (sketch_prompt)
    float influence = 0.7f;            // 0..1: how closely the result follows the sketch
    std::uint32_t width = 1024, height = 1024;  // the sketch's (and the result's) size
    std::uint64_t seed = 0;            // 0 = random
};

// What one curl run gave: the HTTP status (0 = no answer) and curl's own message, if any.
struct CurlOutcome {
    int status = 0;
    std::string message;
};
// Reads what curl printed with `-w "\n%{http_code}\n"` (stderr merged).
CurlOutcome parse_curl_output(const std::string& output);
// "ComfyUI is not running..." style text for a curl failure without an HTTP answer.
std::string describe_curl_failure(const std::string& curl_message, const std::string& service);

// Runs curl for a backend, on the job's thread. cancel() (from the UI thread) ends the request
// that is running and makes later run() calls fail at once, except those marked `even_if_cancelled`
// (a backend telling its server to stop).
class CurlRunner {
public:
    struct Reply {
        int status = 0;        // HTTP status; 0 = no answer (see message)
        std::string message;   // curl's own error text
        std::string body;      // the response body when no body_file was given (up to 1 MiB)
    };

    CurlRunner(std::filesystem::path curl, std::filesystem::path temp_dir) : curl_(std::move(curl)), temp_dir_(std::move(temp_dir)) {}

    // `args`: curl's arguments after the program (no -o/-w/-K/--max-time). `secrets`: curl config
    // text (an API key header), passed in a private temporary file with -K, never on the command
    // line. `body_file`: where the response body goes (empty = returned in Reply::body).
    Reply run(const std::vector<std::string>& args, const std::string& secrets = {}, const std::filesystem::path& body_file = {},
              int timeout_seconds = 60, bool even_if_cancelled = false);
    void cancel();
    bool cancelled() const { return cancelled_; }
    // Sleeps up to `ms`, returning early (false) when cancelled.
    bool wait(int ms) const;

private:
    std::filesystem::path curl_;
    std::filesystem::path temp_dir_;
    std::atomic<bool> cancelled_{false};
    std::mutex mutex_;
    Process* current_ = nullptr;  // the running request, to kill on cancel
    int counter_ = 0;
};

class ImageBackend {
public:
    virtual ~ImageBackend() = default;
    virtual std::string name() const = 0;
    // Cheap (called every frame): empty when it can try to generate; otherwise what the user has to do.
    virtual std::string setup_problem() const = 0;
    // Runs on the job's thread: makes the image at request.output. Empty on success, else why not
    // (when the runner was cancelled the text does not matter).
    virtual std::string generate(const SketchRequest& request, CurlRunner& curl) const = 0;
};

// ---- ComfyUI (local) ---------------------------------------------------------------------------

// The models and server ComfyBackend uses. Defaults: http://127.0.0.1:8188 and FLUX.2 Klein 4B
// (distilled, fp8) with its Qwen3 text encoder and VAE. Overridden by ~/.config/engine/comfyui.json
// ({"url", "unet", "clip", "vae", "steps"}) and the ENGINE_COMFYUI_URL variable.
struct ComfySettings {
    std::string url = "http://127.0.0.1:8188";
    std::string unet = "flux-2-klein-4b-fp8.safetensors";
    std::string clip = "qwen_3_4b.safetensors";
    std::string vae = "flux2-vae.safetensors";
    int steps = 4;
};
ComfySettings load_comfy_settings();
std::filesystem::path comfy_settings_file();

// The prompt the edit model gets: the user's description, framed as "turn this sketch into...",
// with how strictly to follow the sketch taken from the influence.
std::string comfy_edit_prompt(const std::string& prompt, float influence);
// The API-format workflow (FLUX.2 Klein image edit, from ComfyUI's template
// "image_flux2_klein_image_edit_4b_distilled") as JSON text. Its SaveImage node is "19".
std::string comfy_sketch_workflow(const ComfySettings& settings, const std::string& image_name, const std::string& prompt,
                                  std::uint32_t width, std::uint32_t height, std::uint64_t seed);
inline constexpr const char* kComfyOutputNode = "19";
// Reads POST /upload/image's answer: the name to load the image by ("subfolder/name" when in one).
std::string comfy_parse_upload(const std::string& body);
// Reads POST /prompt's answer: the prompt id, or (empty) with `error` set.
std::string comfy_parse_prompt(const std::string& body, std::string& error);
// Reads GET /history/<id>: Pending until the prompt is done; then Ready with the output image's
// file name, subfolder and type, or Failed with `error`.
enum class ComfyHistory { Pending, Ready, Failed };
ComfyHistory comfy_parse_history(const std::string& body, const std::string& prompt_id, std::string& filename,
                                 std::string& subfolder, std::string& type, std::string& error);

class ComfyBackend : public ImageBackend {
public:
    ComfyBackend() = default;
    explicit ComfyBackend(ComfySettings settings) : settings_(std::move(settings)), fixed_(true) {}
    std::string name() const override { return "ComfyUI (local)"; }
    std::string setup_problem() const override { return {}; }
    std::string generate(const SketchRequest& request, CurlRunner& curl) const override;
    // How long to wait for one image (the first one also loads the models).
    int timeout_seconds = 900;
    int poll_ms = 500;

private:
    ComfySettings settings_;
    bool fixed_ = false;  // settings given (tests); otherwise read on each generation
};

// ---- Stability AI (hosted) ---------------------------------------------------------------------

// The curl arguments and secrets for one Stability request (tests check them).
struct CurlCommand {
    std::vector<std::string> args;
    std::string secrets;
};

// Stability AI, "Stable Image Control: Sketch" (POST /v2beta/stable-image/control/sketch): the
// sketch guides the composition with control_strength = influence; the image comes back at the
// sketch's size. The key is read from STABILITY_API_KEY, else from the file
// ~/.config/engine/stability-api-key (an editor opened from the desktop has no shell variables).
class StabilityBackend : public ImageBackend {
public:
    // `key` given: use it (tests); empty: read it as above, on each call.
    explicit StabilityBackend(std::string key = {}) : key_(std::move(key)) {}
    std::string name() const override { return "Stability AI"; }
    std::string setup_problem() const override;
    std::string generate(const SketchRequest& request, CurlRunner& curl) const override;
    CurlCommand command(const SketchRequest& request) const;  // without -o
    std::string describe_error(int status, const std::string& body) const;

    static std::filesystem::path key_file();
    std::string api_key() const;

private:
    std::string key_;
};

// The providers the editor offers, the default first (ComfyUI: free, local).
std::vector<std::shared_ptr<ImageBackend>> make_image_backends();

// ---- The job -------------------------------------------------------------------------------------

// One generation: start() runs the backend on a thread, poll() reports how it is going.
class GenerationJob {
public:
    enum class State { Idle, Running, Done, Failed, Cancelled };

    GenerationJob() = default;
    ~GenerationJob() { cancel(); }
    GenerationJob(const GenerationJob&) = delete;
    GenerationJob& operator=(const GenerationJob&) = delete;

    // `curl`: the program (find_executable("curl") when empty). False (and error()) if it cannot start.
    // The backend must outlive the job's run (the window keeps it in a shared_ptr).
    bool start(std::shared_ptr<const ImageBackend> backend, const SketchRequest& request, const std::filesystem::path& curl = {});
    // Call once per frame: Running until the backend returns, then Done (request().output holds the image) or Failed.
    State poll();
    State state() const { return state_; }
    const std::string& error() const { return error_; }
    const SketchRequest& request() const { return request_; }
    // Ends a running generation (the state becomes Cancelled). Safe to call any time. May wait a
    // moment while the backend tells its server to stop.
    void cancel();

private:
    std::thread worker_;
    std::unique_ptr<CurlRunner> runner_;
    std::shared_ptr<const ImageBackend> backend_;
    std::atomic<bool> finished_{false};
    std::string result_;  // the backend's answer, written by the worker before finished_
    State state_ = State::Idle;
    std::string error_;
    SketchRequest request_;
};

}  // namespace engine::editor
