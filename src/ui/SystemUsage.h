#pragma once
#include <cstdint>
namespace roto {
struct MemoryUse { uint64_t process = 0, total = 0; };
double processCpuSeconds();
MemoryUse memoryUse();
}  // namespace roto
