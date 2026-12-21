"""Cooperative scheduling for the private worker. No changes to global power settings."""
import power_source
import ctypes,os,sys,threading,time
from pathlib import Path

def thermal():
    if sys.platform=="darwin":
        # NSProcessInfo publishes the OS thermal state, including fanless Macs.
        ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
        lib=ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        ptr=ctypes.c_void_p
        for f in (lib.objc_getClass,lib.sel_registerName):
            f.restype=ptr
            f.argtypes=[ctypes.c_char_p]
        send=ctypes.CFUNCTYPE(ptr,ptr,ptr)(("objc_msgSend",lib))
        obj=send(lib.objc_getClass(b"NSProcessInfo"),lib.sel_registerName(b"processInfo"))
        query=ctypes.CFUNCTYPE(ctypes.c_long,ptr,ptr)(("objc_msgSend",lib))
        selector=lib.sel_registerName(b"thermalState")
        return lambda: query(obj,selector)>=2
    if sys.platform.startswith("linux"):
        zones=[]
        for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
            for trip in zone.glob("trip_point_*_type"):
                try:
                    if trip.read_text().strip() in {"hot","passive"}:
                        limit=int(trip.with_name(trip.name[:-4]+"temp").read_text())
                        if limit>0:zones.append((zone/"temp",limit))
                except (OSError,ValueError):pass
        return lambda:any(int(p.read_text())>=limit for p,limit in zones)
    return lambda:False

def power_monitor(plan):
    # Eco already reduces thread count and batch size. Applying background
    # scheduling as well nearly doubled elapsed time on the test Mac.
    if plan.get("profile")=="eco":
        return None
    return power_source.Monitor()

def cpu_ticks():
    """Darwin host CPU_LOAD_INFO in user, system, idle, nice order."""
    lib=ctypes.CDLL(None)
    port=lib.mach_host_self()
    try:
        ticks=(ctypes.c_uint32*4)()
        count=ctypes.c_uint32(4)
        if lib.host_statistics(port,3,ticks,ctypes.byref(count)) or count.value!=4:
            raise OSError("CPU counters unavailable")
        return tuple(ticks)
    finally:
        lib.mach_port_deallocate(ctypes.c_uint32.in_dll(lib,"mach_task_self_"),port)


def saturated(previous,current):
    if previous is None:return False
    # Kernel counters are unsigned and may wrap on long-running laptops.
    delta=[(a-b)&0xffffffff for a,b in zip(current,previous)]
    return delta[2]*100 < 3*sum(delta)


class Pressure:
    def __init__(self):
        self.prev=None
        try:self.hot=thermal()
        except (OSError,AttributeError,ValueError):self.hot=lambda:False
    def __call__(self):
        try:
            if self.hot():return "thermal"
        except (ValueError,OSError):pass
        if sys.platform=="darwin":
            # Load average can stay high long after a burst. Background QoS
            # also throttles Metal, even on fully cached follow-up requests.
            try:
                old,self.prev=self.prev,cpu_ticks()
                return "busy" if saturated(old,self.prev) else None
            except (AttributeError,OSError,ValueError):
                self.prev=None  # fall back to load average
        if os.name=="nt":
            values=[ctypes.c_ulonglong() for _ in range(3)]
            if not ctypes.windll.kernel32.GetSystemTimes(*(ctypes.byref(x) for x in values)):return None
            idle,kernel,user=[x.value for x in values]
            now=(idle,kernel+user)
            old,self.prev=self.prev,now
            if old and now[1]>old[1] and idle-old[0]<.03*(now[1]-old[1]):return "busy"
        elif sys.platform.startswith("linux"):
            for f in ("/sys/fs/cgroup/cpu.pressure","/proc/pressure/cpu"):
                try:
                    rate=float(Path(f).read_text().split("avg10=")[1].split()[0])
                    return "busy" if rate>30 else None
                except (IndexError,OSError,ValueError):pass
        if hasattr(os,"getloadavg") and os.getloadavg()[0]>1.25*(os.cpu_count() or 1):return "busy"
        return None

def schedule(proc,slow):
    if proc.poll() is not None:return False
    if sys.platform=="darwin":
        os.setpriority(4,proc.pid,0x1000 if slow else 0)
    elif os.name=="nt":
        if not ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(int(proc._handle)),0x4000 if slow else 0x20):
            raise ctypes.WinError()
    elif sys.platform.startswith("linux"):
        # SCHED_BATCH preserves nice level and can be reversed unprivileged.
        changed=0
        for task in Path(f"/proc/{proc.pid}/task").iterdir():
            try:
                tid=int(task.name)
                if os.sched_getscheduler(tid) in (os.SCHED_OTHER,os.SCHED_BATCH):
                    os.sched_setscheduler(tid,os.SCHED_BATCH if slow else os.SCHED_OTHER,os.sched_param(0))
                    changed+=1
            except ProcessLookupError:pass
        return bool(changed)
    else:return False
    return True

class Governor:
    def __init__(self,proc,sensor=None,interval=2,power=None):
        self.power=power
        self.proc=proc
        self.sensor=sensor or Pressure()
        self.interval=interval
        self.slow=False
        self.busy=self.clear=0
        self.changes=[]
        self.stop=threading.Event()
        self.thread=threading.Thread(target=self.run,daemon=True)
    def tick(self):
        signal=self.sensor()
        if self.power and self.power() and signal!="thermal":
            signal="battery"
        self.busy=self.busy+1 if signal else 0
        self.clear=0 if signal else self.clear+1
        want=signal in ("thermal","battery") or self.busy>=2 or (self.slow and self.clear<3)
        if want!=self.slow and schedule(self.proc,want):
            self.slow=want
            self.changes.append((time.monotonic(),signal or "normal"))
            self.changes=self.changes[-32:]
    def run(self):
        while not self.stop.is_set():
            try:self.tick()
            except (OSError,ValueError,AttributeError):pass
            self.stop.wait(self.interval)
    def start(self):
        self.thread.start()
        return self
    def close(self):
        self.stop.set()
        self.thread.join()


def worker_clock(pid):
    """Darwin rusage_info_v2 and mach_absolute_time use the same tick units."""
    import struct
    lib = ctypes.CDLL("/usr/lib/libproc.dylib")
    absolute = ctypes.CDLL(None).mach_absolute_time
    absolute.restype = ctypes.c_uint64
    data = ctypes.create_string_buffer(512)
    if lib.proc_pid_rusage(pid, 2, data) != 0:
        raise OSError("Worker CPU counters unavailable")
    # The first 16 bytes are the UUID. Only read user and system CPU time.
    return absolute(), sum(struct.unpack_from("QQ", data, 16))


class MetalPressure:
    """Avoid moving a GPU-bound worker into macOS background GPU scheduling
    on host CPU saturation alone. Never filter thermal or power signals.
    """
    def __init__(self, pid):
        self.pid = pid
        self.pressure = Pressure()
        self.previous = None
        self.light = 0

    def __call__(self):
        signal = self.pressure()
        if signal == "thermal":
            self.previous = None
            return signal
        try:
            previous = self.previous
            now, used = self.previous = worker_clock(self.pid)
        except (OSError, AttributeError, ValueError):
            self.previous = None
            return signal
        if signal == "busy" and previous is not None:
            elapsed = now - previous[0]
            cpu = used - previous[1]
            # Below half a CPU core, lowering the whole worker's priority
            # can stall GPU submission while returning little CPU capacity.
            if 0 <= 2 * cpu < elapsed:
                self.light += 1
                return None
        return signal


def metal_sensor(pid, plan):
    if (sys.platform == "darwin" and plan.get("route") == "metal"
            and plan.get("backend") == "metal" and plan.get("selection") == "guarded"
            and plan.get("profile") == "adaptive" and not plan.get("fallback")
            and not plan.get("reduced") and plan.get("weight_bytes", 0) > 4 << 30):
        return MetalPressure(pid)
    return None
