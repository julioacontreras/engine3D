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
// image generator, which sends back an image. Each generation runs on the job's own thread, so
// nothing blocks the frame loop. Servers are reached with `curl` child processes ("Cancel" just
// ends the process); no HTTP library: curl ships with macOS, Windows 10+ and Linux.
//
// Providers are ImageBackend implementations; the window only sees the interface:
// - LocalBackend: built in (engine-imagegen, tools/imagegen), FLUX.2 Klein image edit on this
//   computer, no server, no account. The default.
// - ComfyBackend: a ComfyUI running on this computer (free, no account), the same model.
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

// How a generation is going, as the backend last reported it. `stage` empty: nothing reported.
struct GenerationProgress {
    std::string stage;  // "loading", "sampling", ... (the backend's words)
    int completed = 0;
    int total = 0;      // 0 = unknown
};

// What a backend gets while it runs, on the job's thread: curl, whether the user cancelled,
// and where to report progress (read from the UI thread).
class JobContext {
public:
    explicit JobContext(CurlRunner& runner) : curl(runner) {}
    CurlRunner& curl;
    bool cancelled() const { return curl.cancelled(); }
    // Sleeps up to `ms`, returning early (false) when cancelled.
    bool wait(int ms) const { return curl.wait(ms); }
    void report(std::string stage, int completed, int total);
    GenerationProgress progress() const;

private:
    mutable std::mutex mutex_;
    GenerationProgress progress_;
};

class ImageBackend {
public:
    virtual ~ImageBackend() = default;
    virtual std::string name() const = 0;
    // Cheap (called every frame): empty when it can try to generate; otherwise what the user has to do.
    virtual std::string setup_problem() const = 0;
    // Runs on the job's thread: makes the image at request.output. Empty on success, else why not
    // (when the job was cancelled the text does not matter).
    virtual std::string generate(const SketchRequest& request, JobContext& job) const = 0;
    // False when it never runs curl (GenerationJob then does not need it).
    virtual bool uses_curl() const { return true; }
    // A model kept in memory between generations (LocalBackend): whether one is, and freeing it.
    virtual bool model_loaded() const { return false; }
    virtual void unload_model() const {}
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

// The prompt the edit model (FLUX.2 Klein, local or in ComfyUI) gets: the user's description,
// framed as "turn this sketch into...", with how strictly to follow the sketch taken from the influence.
std::string sketch_edit_prompt(const std::string& prompt, float influence);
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
    std::string generate(const SketchRequest& request, JobContext& job) const override;
    // How long to wait for one image (the first one also loads the models).
    int timeout_seconds = 900;
    int poll_ms = 500;

private:
    ComfySettings settings_;
    bool fixed_ = false;  // settings given (tests); otherwise read on each generation
};

// ---- Built in (local) -------------------------------------------------------------------------

// engine-imagegen (tools/imagegen/main.cpp): stable-diffusion.cpp running FLUX.2 Klein 4B image
// edit, the sketch as the reference image. The editor starts it on the first generation and keeps
// it running (one for the whole editor, shared by every Sketch window), so the models load once;
// "Unload model" or quitting ends it. It speaks JSON lines (see main.cpp).
//
// Settings: ~/.config/engine/imagegen.json ({"program", "diffusion_model", "text_encoder", "vae",
// "steps"}). Model names without a folder are looked for in local_models_dir(). The program:
// next to the editor's executable when not given.
struct LocalSettings {
    std::filesystem::path program;  // empty = engine-imagegen next to the editor
    std::filesystem::path diffusion_model = "flux-2-klein-4b-fp8.safetensors";
    std::filesystem::path text_encoder = "qwen_3_4b.safetensors";
    std::filesystem::path vae = "flux2-vae.safetensors";
    int steps = 4;
};
LocalSettings load_local_settings();
std::filesystem::path local_settings_file();
// ~/.local/share/engine/models: where model files named without a folder are.
std::filesystem::path local_models_dir();
// The program to run: settings.program, else engine-imagegen next to the editor (empty if missing).
std::filesystem::path local_program(const LocalSettings& settings);
// The command line that starts the program with the settings' models (full paths).
std::vector<std::string> local_worker_command(const LocalSettings& settings);
// The request line for one generation (without the newline).
std::string local_generate_line(std::int64_t id, const SketchRequest& request, int steps, std::uint64_t seed);

class LocalBackend : public ImageBackend {
public:
    LocalBackend() = default;
    explicit LocalBackend(LocalSettings settings) : settings_(std::move(settings)), fixed_(true) {}
    std::string name() const override { return "Built-in (local)"; }
    // Cheap enough per frame: a few file checks.
    std::string setup_problem() const override;
    std::string generate(const SketchRequest& request, JobContext& job) const override;
    bool uses_curl() const override { return false; }
    bool model_loaded() const override;
    void unload_model() const override;
    // Longest wait without any word from the program (loading the models can take a minute).
    int silence_timeout_seconds = 300;

private:
    LocalSettings settings() const;
    LocalSettings settings_;
    bool fixed_ = false;  // settings given (tests); otherwise read on each call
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
    std::string generate(const SketchRequest& request, JobContext& job) const override;
    CurlCommand command(const SketchRequest& request) const;  // without -o
    std::string describe_error(int status, const std::string& body) const;

    static std::filesystem::path key_file();
    std::string api_key() const;

private:
    std::string key_;
};

// The providers the editor offers, the default first (built in: free, local, nothing to start).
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

    // `curl`: the program (find_executable("curl") when empty; only needed when the backend
    // uses_curl()). False (and error()) if it cannot start.
    // The backend must outlive the job's run (the window keeps it in a shared_ptr).
    bool start(std::shared_ptr<const ImageBackend> backend, const SketchRequest& request, const std::filesystem::path& curl = {});
    // Call once per frame: Running until the backend returns, then Done (request().output holds the image) or Failed.
    State poll();
    State state() const { return state_; }
    // What the backend last reported while Running (empty stage otherwise).
    GenerationProgress progress() const;
    const std::string& error() const { return error_; }
    const SketchRequest& request() const { return request_; }
    // Ends a running generation (the state becomes Cancelled). Safe to call any time. May wait a
    // moment while the backend tells its server to stop.
    void cancel();

private:
    std::thread worker_;
    std::unique_ptr<CurlRunner> runner_;
    std::unique_ptr<JobContext> context_;
    std::shared_ptr<const ImageBackend> backend_;
    std::atomic<bool> finished_{false};
    std::string result_;  // the backend's answer, written by the worker before finished_
    State state_ = State::Idle;
    std::string error_;
    SketchRequest request_;
};

}  // namespace engine::editor
