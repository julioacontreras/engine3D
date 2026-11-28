#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

// Filesystem helpers. Thin wrappers over std::filesystem with error strings that are
// fit for logs. All blocking: call them at startup or from loader threads, never from
// the per-frame path.
namespace engine::fs {

// Resolves `path` (relative to the working directory, or absolute) to an absolute,
// normalized directory path. Fails if it does not exist or is not a directory.
std::optional<std::filesystem::path> resolve_directory(std::string_view path, std::string& error);

bool is_regular_file(const std::filesystem::path& path);

// Reads a whole file as bytes into a string. Fails with a message on any I/O error.
std::optional<std::string> read_text_file(const std::filesystem::path& path, std::string& error);

// Folder that contains the running executable (or the app bundle's resources folder
// on macOS). Empty if the OS does not say.
std::filesystem::path executable_directory();

}  // namespace engine::fs
