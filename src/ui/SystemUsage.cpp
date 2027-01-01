#include "ui/SystemUsage.h"
#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#else
#include <cstdio>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace roto {
#if defined(_WIN32)
double processCpuSeconds() {
    FILETIME c, e, k, u;
    GetProcessTimes(GetCurrentProcess(), &c, &e, &k, &u);
    auto s = [](FILETIME t) { return ((uint64_t(t.dwHighDateTime) << 32) | t.dwLowDateTime) / 1e7; };
    return s(k) + s(u);
}
MemoryUse memoryUse() {
    PROCESS_MEMORY_COUNTERS p{};
    K32GetProcessMemoryInfo(GetCurrentProcess(), &p, sizeof p);
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof m;
    GlobalMemoryStatusEx(&m);
    return {p.WorkingSetSize, m.ullTotalPhys};
}
#else
double processCpuSeconds() {
    rusage r{};
    getrusage(RUSAGE_SELF, &r);
    return r.ru_utime.tv_sec + r.ru_stime.tv_sec + (r.ru_utime.tv_usec + r.ru_stime.tv_usec) / 1e6;
}
#if defined(__APPLE__)
MemoryUse memoryUse() {
    MemoryUse u;
    mach_task_basic_info i{};
    mach_msg_type_number_t n = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&i), &n) == KERN_SUCCESS) u.process = i.resident_size;
    size_t s = sizeof u.total;
    sysctlbyname("hw.memsize", &u.total, &s, nullptr, 0);
    return u;
}
#else
MemoryUse memoryUse() {
    MemoryUse u;
    const uint64_t page = uint64_t(sysconf(_SC_PAGESIZE));
    u.total = uint64_t(sysconf(_SC_PHYS_PAGES)) * page;
    if (FILE* f = fopen("/proc/self/statm", "r")) {
        unsigned long size = 0, rss = 0;
        if (fscanf(f, "%lu %lu", &size, &rss) == 2) u.process = rss * page;
        fclose(f);
    }
    return u;
}
#endif
#endif
}  // namespace roto
