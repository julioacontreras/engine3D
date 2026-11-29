#pragma once

// Internal helpers around nlohmann/json for the engine's own readers (game.json, scene
// files). Include only from .cpp files: nlohmann types stay out of the public headers.
//
// Every reader reports problems the same way, so that a person or an AI assistant
// editing the file can fix it without guessing:
//
//   <file>: <key path>: <what is wrong>; <what was expected>
//   scenes/main.json: entities[2].transform.position: expected an array of 3 numbers, got a string
//
// Syntax errors carry the line and column instead of a key path.

#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace engine::json {

// ordered_json keeps the key order of the file, so saved files read like hand-written ones.
using Value = nlohmann::ordered_json;

struct ParseResult {
    Value value;
    std::string error;  // "line L, column C: ..." on a syntax error; empty on success
    bool ok() const { return error.empty(); }
};

// Parses a whole document (no comments, no trailing commas: strict RFC 8259).
ParseResult parse(std::string_view text);

// "a string", "a number", "an object", ... for messages.
std::string_view describe(const Value& v);

// Key paths: "entities[2].transform" + "position" -> "entities[2].transform.position".
std::string join(std::string_view path, std::string_view key);
std::string join(std::string_view path, std::size_t index);

// Collects the problems found while reading a document. Errors make the document
// unusable; warnings are reported and the reader carries on with a default.
struct Diagnostics {
    std::vector<std::string> errors;
    std::vector<std::string> warnings;

    void error(std::string_view path, std::string_view message);
    void warn(std::string_view path, std::string_view message);
    bool ok() const { return errors.empty(); }
};

// Warns about every key of `object` that is not in `known` (typos, keys from another
// version). `known` is a list of the accepted keys.
void warn_unknown_keys(const Value& object, std::string_view path, std::initializer_list<std::string_view> known,
                       Diagnostics& diag);

// The double whose shortest decimal form is the shortest form of the float `f`, so that
// saved files show 0.1 rather than 0.10000000149011612 (values are stored as floats).
double tidy(float f);

}  // namespace engine::json
