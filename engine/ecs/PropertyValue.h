#pragma once

// A small JSON-like value for data that the engine stores without interpreting it:
// the properties of a Script component (from the scene file, handed to Lua as a table).
// Keeps key order, so a scene file saves back in the order it was written.

#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace engine {

struct PropertyValue {
    using Array = std::vector<PropertyValue>;
    using Object = std::vector<std::pair<std::string, PropertyValue>>;  // ordered, unique keys

    std::variant<std::monostate, bool, double, std::string, Array, Object> data;

    PropertyValue() = default;
    PropertyValue(bool b) : data(b) {}                    // NOLINT(google-explicit-constructor)
    PropertyValue(double d) : data(d) {}                  // NOLINT(google-explicit-constructor)
    PropertyValue(std::string s) : data(std::move(s)) {}  // NOLINT(google-explicit-constructor)
    PropertyValue(Array a) : data(std::move(a)) {}        // NOLINT(google-explicit-constructor)
    PropertyValue(Object o) : data(std::move(o)) {}       // NOLINT(google-explicit-constructor)

    bool is_null() const { return std::holds_alternative<std::monostate>(data); }
    const bool* as_bool() const { return std::get_if<bool>(&data); }
    const double* as_number() const { return std::get_if<double>(&data); }
    const std::string* as_string() const { return std::get_if<std::string>(&data); }
    const Array* as_array() const { return std::get_if<Array>(&data); }
    const Object* as_object() const { return std::get_if<Object>(&data); }

    // Object member lookup; nullptr if this is not an object or the key is missing.
    const PropertyValue* find(std::string_view key) const;

    bool operator==(const PropertyValue& other) const;
};

}  // namespace engine
