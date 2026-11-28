#include "platform/FileSystem.h"

#include <SDL3/SDL_filesystem.h>

#include <format>
#include <fstream>
#include <system_error>

namespace engine::fs {

namespace stdfs = std::filesystem;

std::optional<stdfs::path> resolve_directory(std::string_view path, std::string& error) {
    std::error_code ec;
    const stdfs::path input{std::string(path)};
    const stdfs::path absolute = stdfs::absolute(input, ec);
    if (ec) {
        error = std::format("cannot resolve '{}': {}", path, ec.message());
        return std::nullopt;
    }
    const auto status = stdfs::status(absolute, ec);
    if (ec || !stdfs::exists(status)) {
        error = std::format("'{}' does not exist", absolute.string());
        return std::nullopt;
    }
    if (!stdfs::is_directory(status)) {
        error = std::format("'{}' is not a folder", absolute.string());
        return std::nullopt;
    }
    // weakly_canonical resolves symlinks and "..", and keeps the trailing name intact.
    stdfs::path canonical = stdfs::weakly_canonical(absolute, ec);
    if (ec) canonical = absolute.lexically_normal();
    return canonical;
}

bool is_regular_file(const stdfs::path& path) {
    std::error_code ec;
    return stdfs::is_regular_file(path, ec);
}

std::optional<std::string> read_text_file(const stdfs::path& path, std::string& error) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        error = std::format("cannot open '{}'", path.string());
        return std::nullopt;
    }
    std::error_code ec;
    const auto size = stdfs::file_size(path, ec);
    std::string data;
    if (!ec) data.reserve(static_cast<std::size_t>(size));
    data.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    if (file.bad()) {
        error = std::format("error while reading '{}'", path.string());
        return std::nullopt;
    }
    return data;
}

stdfs::path executable_directory() {
    const char* base = SDL_GetBasePath();  // owned by SDL, cached
    return base != nullptr ? stdfs::path(base) : stdfs::path{};
}

}  // namespace engine::fs
