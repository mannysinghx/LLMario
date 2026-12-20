// Skip a bounded GGUF string array. No allocation, writes or pointer retention.
#include <stdint.h>
#include <stddef.h>
int64_t skip_strings(const unsigned char *base, size_t length, size_t offset, size_t count) {
    if (offset > length || count > (length-offset)/8) return -1;
    for (size_t i=0; i<count; ++i) {
        if (length-offset < 8) return -1;
        uint64_t size = 0;
        for (int k=0; k<8; ++k) size |= (uint64_t)base[offset+k] << (8*k);
        offset += 8;
        if (size > length-offset) return -1;
        offset += (size_t)size;
    }
    return (int64_t)offset;
}

#ifdef __APPLE__
#include <mach/mach.h>
#include <sys/sysctl.h>
#include <unistd.h>

// Match the free + inactive policy of the vm_stat fallback. Mach includes
// speculative pages in free_count, whereas vm_stat separates them.
int64_t desktop_available(void) {
    vm_statistics64_data_t stats = {0};
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    mach_port_t host = mach_host_self();
    kern_return_t rc = host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&stats, &n);
    mach_port_deallocate(mach_task_self(), host);
    if (rc != KERN_SUCCESS || n < HOST_VM_INFO64_REV0_COUNT ||
            stats.speculative_count > stats.free_count) return -1;
    int pressure = 0;
    size_t size = sizeof pressure;
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &pressure, &size, NULL, 0) ||
            size != sizeof pressure) return -1;
    if (pressure >= 4) return 0;
    int64_t pages = (int64_t)stats.free_count - stats.speculative_count + stats.inactive_count;
    return pages * getpagesize();
}
#endif

#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/ps/IOPowerSources.h>
#include <stdio.h>

// Read a fresh snapshot on each request, including when the laptop is unplugged.
int desktop_power(void) {
    CFTypeRef info = IOPSCopyPowerSourcesInfo();
    if (!info) return -1;
    CFStringRef source = IOPSGetProvidingPowerSourceType(info);
    int status = -1;
    if (source && CFEqual(source, CFSTR(kIOPMACPowerKey))) status = 0;
    if (source && CFEqual(source, CFSTR(kIOPMBatteryPowerKey))) status = 1;
    CFRelease(info);
    return status;
}

int desktop_cores(void) {
    int cores = 0;
    size_t size = sizeof cores;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &cores, &size, NULL, 0)
        || size != sizeof cores) return 0;
    return cores;
}

int desktop_hardware(char *out, size_t length) {
    char brand[256] = {0};
    uint64_t ram = 0;
    int cores = 0;
    size_t n = sizeof brand, r = sizeof ram, c = sizeof cores;
    if (sysctlbyname("machdep.cpu.brand_string", brand, &n, NULL, 0)
        || sysctlbyname("hw.memsize", &ram, &r, NULL, 0)
        || sysctlbyname("hw.physicalcpu", &cores, &c, NULL, 0)
        || r != sizeof ram || c != sizeof cores || !ram || cores < 1 || !brand[0]) return 0;
    brand[sizeof brand - 1] = 0;
    int size = snprintf(out, length, "%s\n%llu\n%d", brand, (unsigned long long)ram, cores);
    return size > 0 && (size_t)size < length;
}
#endif
