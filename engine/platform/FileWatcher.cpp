#include "platform/FileWatcher.h"

#include <algorithm>
#include <chrono>
#include <map>
#include <system_error>

namespace engine {

void FileWatcher::start(Config config) {
    stop();
    config_ = std::move(config);
    stop_ = false;
    thread_ = std::thread([this] { run(); });
}

void FileWatcher::stop() {
    if (!thread_.joinable()) return;
    {
        std::lock_guard lock(mutex_);
        stop_ = true;
    }
    wake_.notify_all();
    thread_.join();
}

bool FileWatcher::poll(std::vector<std::filesystem::path>& out) {
    if (!has_changes_.load(std::memory_order_acquire)) return false;
    std::unique_lock lock(mutex_, std::try_to_lock);
    if (!lock.owns_lock()) return false;
    for (auto& p : changed_) out.push_back(std::move(p));
    changed_.clear();
    has_changes_.store(false, std::memory_order_release);
    return !out.empty();
}

void FileWatcher::scan(std::vector<std::pair<std::filesystem::path, FileState>>& out) const {
    out.clear();
    for (const auto& folder : config_.folders) {
        std::error_code ec;
        if (!std::filesystem::is_directory(folder, ec)) continue;
        for (auto it = std::filesystem::recursive_directory_iterator(folder, ec);
             !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
            if (!it->is_regular_file(ec)) continue;
            const auto& path = it->path();
            if (!config_.extensions.empty() &&
                std::find(config_.extensions.begin(), config_.extensions.end(), path.extension().string()) ==
                    config_.extensions.end()) {
                continue;
            }
            FileState s;
            s.time = it->last_write_time(ec);
            s.size = it->file_size(ec);
            if (!ec) out.emplace_back(path, s);
        }
    }
}

void FileWatcher::run() {
    std::map<std::filesystem::path, FileState> reported, seen;
    std::vector<std::pair<std::filesystem::path, FileState>> current;
    scan(current);
    for (const auto& [p, s] : current) reported[p] = seen[p] = s;

    std::unique_lock lock(mutex_);
    while (!stop_) {
        wake_.wait_for(lock, std::chrono::milliseconds(config_.interval_ms), [this] { return stop_; });
        if (stop_) break;
        lock.unlock();
        scan(current);
        std::vector<std::filesystem::path> found;
        std::map<std::filesystem::path, FileState> next;
        for (const auto& [p, s] : current) {
            next[p] = s;
            const auto r = reported.find(p);
            const auto prev = seen.find(p);
            const bool changed = r == reported.end() || !(r->second == s);
            const bool stable = prev != seen.end() && prev->second == s;
            if (changed && stable) {
                reported[p] = s;
                found.push_back(p);
            }
        }
        seen = std::move(next);
        lock.lock();
        if (!found.empty()) {
            for (auto& p : found) changed_.push_back(std::move(p));
            has_changes_.store(true, std::memory_order_release);
        }
    }
}

}  // namespace engine
