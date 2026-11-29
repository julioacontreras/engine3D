#include "ecs/PropertyValue.h"

namespace engine {

const PropertyValue* PropertyValue::find(std::string_view key) const {
    const Object* o = as_object();
    if (o == nullptr) return nullptr;
    for (const auto& [k, v] : *o) {
        if (k == key) return &v;
    }
    return nullptr;
}

bool PropertyValue::operator==(const PropertyValue& other) const { return data == other.data; }

}  // namespace engine
