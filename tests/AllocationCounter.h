#pragma once

// Calls of the global operator new in the test binary so far (tests/animation/AllocationTests.cpp
// replaces operator new with a counting version). Compare two readings around code that must not
// allocate.

#include <cstdint>

namespace engine::test {
std::uint64_t allocation_count();
}
