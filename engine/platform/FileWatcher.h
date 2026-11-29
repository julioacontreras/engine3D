#pragma once

// Polling file watcher for hot reloading (scenes, scripts). A worker thread scans the
// given folders a few times per second (std::filesystem; no OS notification API), and
// the main thread collects the changes with poll(), which never blocks and does not
// allocate when nothing changed.
//
// A change is reported once the file's modification time and size have been stable for
// one scan, so a file that an editor writes in several steps is reported once, complete.
// New files are reported too; deleted files are not.

#include <atomic>
#include <condition_variable>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace engine {

class FileWatcher {
public:
    struct Config {
        std::vector<std::filesystem::path> folders;  // watched recursively; missing ones are skipped
        std::vector<std::string> extensions;         // e.g. {".lua", ".json"}; empty = every file
        int interval_ms = 250;
    };

    FileWatcher() = default;
    ~FileWatcher() { stop(); }
    FileWatcher(const FileWatcher&) = delete;
    FileWatcher& operator=(const FileWatcher&) = delete;

    void start(Config config);
    void stop();
    bool running() const { return thread_.joinable(); }

    // Appends the files that changed since the last call (absolute paths) to `out`.
    // Returns false without waiting if there are none or the worker holds the lock.
    bool poll(std::vector<std::filesystem::path>& out);

private:
    struct FileState {
        std::filesystem::file_time_type time{};
        std::uintmax_t size = 0;
        bool operator==(const FileState&) const = default;
    };
    void run();
    void scan(std::vector<std::pair<std::filesystem::path, FileState>>& out) const;

    Config config_;
    std::thread thread_;
    std::mutex mutex_;  // guards changed_ and stop_
    std::condition_variable wake_;
    bool stop_ = false;
    std::vector<std::filesystem::path> changed_;
    std::atomic<bool> has_changes_{false};
};

}  // namespace engine
