// Free VRAM as the driver sees it, over all processes.
//
// Vulkan's memory budget (VK_EXT_memory_budget) only knows this process's share: with other programs holding
// VRAM it still reports most of the card as free, and allocating that much overcommits the card. NVML (part of
// the NVIDIA driver) reports what is really used. Returns 0 when it cannot tell (not Windows + NVIDIA, no
// nvml.dll, or no GPU with that name).
#include <cstdint>
#include <cstring>

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

// The shared expert arena now owns a copy. Trim whole pages of the read-only GGUF
// mapping from this process's working set; the mapping stays valid for fallback.
void qw_release_mapped_pages(const void* data, size_t bytes) {
    static const uintptr_t page_size = [] {
        SYSTEM_INFO info;
        GetSystemInfo(&info);
        return static_cast<uintptr_t>(info.dwPageSize);
    }();
    const uintptr_t address = reinterpret_cast<uintptr_t>(data);
    const uintptr_t begin = (address + page_size - 1) & ~(page_size - 1);
    const uintptr_t end = (address + bytes) & ~(page_size - 1);
    if (end > begin) VirtualUnlock(reinterpret_cast<void*>(begin), end - begin);
}

uint64_t qw_system_free_vram(const char* device_name) {
    HMODULE h = LoadLibraryA("nvml.dll");
    if (!h) return 0;
    struct Mem { unsigned long long total, free, used; };
    using Init = int (*)();
    using Count = int (*)(unsigned*);
    using Handle = int (*)(unsigned, void**);
    using Name = int (*)(void*, char*, unsigned);
    using Info = int (*)(void*, Mem*);
    const Init init = (Init)GetProcAddress(h, "nvmlInit_v2"), shutdown = (Init)GetProcAddress(h, "nvmlShutdown");
    const Count count = (Count)GetProcAddress(h, "nvmlDeviceGetCount_v2");
    const Handle handle = (Handle)GetProcAddress(h, "nvmlDeviceGetHandleByIndex_v2");
    const Name name = (Name)GetProcAddress(h, "nvmlDeviceGetName");
    const Info info = (Info)GetProcAddress(h, "nvmlDeviceGetMemoryInfo");
    uint64_t free = 0;
    if (init && shutdown && count && handle && name && info && init() == 0) {
        unsigned n = 0;
        if (count(&n) == 0)
            for (unsigned i = 0; i < n; i++) {
                void* dev = nullptr;
                char nm[96] = {};
                Mem m{};
                if (handle(i, &dev) || name(dev, nm, sizeof nm) || info(dev, &m)) continue;
                // the Vulkan name is the NVML name, sometimes with a prefix; one GPU needs no match
                if (n == 1 || std::strstr(device_name, nm) || std::strstr(nm, device_name)) {
                    free = m.free;
                    break;
                }
            }
        shutdown();
    }
    FreeLibrary(h);
    return free;
}

// Physical RAM that can be taken without paging (free pages and the file cache), 0 = unknown.
uint64_t qw_available_ram() {
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    return GlobalMemoryStatusEx(&ms) ? ms.ullAvailPhys : 0;
}

// Total usable physical RAM reported by the OS, 0 = unknown.
uint64_t qw_total_ram() {
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    return GlobalMemoryStatusEx(&ms) ? ms.ullTotalPhys : 0;
}
#else
#include <unistd.h>
void qw_release_mapped_pages(const void*, size_t) {}
uint64_t qw_system_free_vram(const char*) { return 0; }
uint64_t qw_available_ram() {
    const long pages = sysconf(_SC_AVPHYS_PAGES), size = sysconf(_SC_PAGESIZE);
    return pages > 0 && size > 0 ? (uint64_t)pages * (uint64_t)size : 0;
}
uint64_t qw_total_ram() {
    const long pages = sysconf(_SC_PHYS_PAGES), size = sysconf(_SC_PAGESIZE);
    return pages > 0 && size > 0 ? (uint64_t)pages * (uint64_t)size : 0;
}
#endif
