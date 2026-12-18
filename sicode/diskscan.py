"""Fast, strictly read-only disk-space and memory footprint scanner."""
import ctypes
from datetime import datetime
import heapq
import os
import queue
import shutil
import stat
import threading
import time

from . import sysinfo

REPARSE_ATTR = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
SPECIAL_SIZE_ATTRS = (
    getattr(stat, "FILE_ATTRIBUTE_SPARSE_FILE", 0x200)
    | getattr(stat, "FILE_ATTRIBUTE_COMPRESSED", 0x800)
    | getattr(stat, "FILE_ATTRIBUTE_OFFLINE", 0x1000)
    | 0x40000    # FILE_ATTRIBUTE_RECALL_ON_OPEN
    | 0x400000   # FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS
)

_k32 = None
if os.name == "nt":
    try:
        _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        _k32.GetCompressedFileSizeW.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_ulong)]
        _k32.GetCompressedFileSizeW.restype = ctypes.c_ulong
    except OSError:
        _k32 = None


def fmt_bytes(n):
    n = float(max(0, n))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024.0 or unit == "TiB":
            return f"{int(n)} B" if unit == "B" else f"{n:.2f} {unit}"
        n /= 1024.0
    return f"{n:.2f} TiB"


def _allocated_size(path, logical_size, attrs):
    """True bytes allocated on disk on Windows (handles sparse files and cloud-only placeholders)."""
    if _k32 is None or (logical_size < 64 * 1024 * 1024 and not (attrs & SPECIAL_SIZE_ATTRS)):
        return logical_size
    ctypes.set_last_error(0)
    hi = ctypes.c_ulong(0)
    lo = _k32.GetCompressedFileSizeW(path, ctypes.byref(hi))
    if lo == 0xFFFFFFFF and ctypes.get_last_error() != 0:
        return logical_size
    return (hi.value << 32) | lo


def resolve_scan_target(path, workspace_root=None):
    """Normalize a local drive or directory path; reject UNC/network shares."""
    raw = (path or "").strip()
    if not raw:
        raw = "C:\\" if os.name == "nt" else "/"
    raw = os.path.expanduser(os.path.expandvars(raw))
    if os.name == "nt":
        if len(raw) == 1 and raw.isalpha():
            raw = raw.upper() + ":\\"
        elif len(raw) == 2 and raw[0].isalpha() and raw[1] == ":":
            raw = raw[0].upper() + ":\\"
    if raw.startswith(("\\\\", "//")):
        raise ValueError("Network/UNC shares are not scanned; choose a local drive or folder.")
    if not os.path.isabs(raw) and workspace_root:
        raw = os.path.join(workspace_root, raw)
    target = os.path.abspath(raw)
    drive, _ = os.path.splitdrive(target)
    if drive.startswith(("\\\\", "//")):
        raise ValueError("Network/UNC shares are not scanned; choose a local drive or folder.")
    if not os.path.exists(target):
        raise FileNotFoundError(f"Path does not exist: {target}")
    return target


def _known_hotspot_candidates(root):
    """High-value cache, temp, trace, package and download directories inside root."""
    if os.name != "nt":
        home = os.path.expanduser("~")
        candidates = [
            ("/tmp", "System temp"),
            ("/var/tmp", "Persistent temp"),
            ("/var/log", "System logs"),
            (os.path.join(home, ".cache"), "User .cache (AI models, pip, browsers)"),
            (os.path.join(home, "Downloads"), "User Downloads"),
        ]
    else:
        drive, _ = os.path.splitdrive(root)
        drv = (drive or "C:") + "\\"
        home = os.path.expanduser("~")
        local = os.environ.get("LOCALAPPDATA") or os.path.join(home, "AppData", "Local")
        roaming = os.environ.get("APPDATA") or os.path.join(home, "AppData", "Roaming")
        progdata = os.environ.get("ProgramData") or os.path.join(drv, "ProgramData")
        windir = os.environ.get("SystemRoot") or os.path.join(drv, "Windows")
        candidates = [
            (os.path.join(drv, "$Recycle.Bin"), "Recycle Bin"),
            (os.path.join(windir, "Temp"), "Windows Temp"),
            (os.path.join(windir, "SoftwareDistribution", "Download"), "Windows Update download cache"),
            (os.path.join(windir, "LiveKernelReports"), "Windows kernel crash dumps"),
            (os.path.join(progdata, "Microsoft", "Windows", "WER"), "Windows Error Reporting archives"),
            (os.path.join(progdata, "Epic", "EpicGamesLauncher", "VaultCache"), "Epic Launcher VaultCache"),
            (os.path.join(progdata, "Epic", "UnrealBuildAccelerator"), "Unreal Build Accelerator cache"),
            (os.path.join(local, "Temp"), "User Temp (%LOCALAPPDATA%\\Temp)"),
            (os.path.join(local, "CrashDumps"), "Application crash dumps"),
            (os.path.join(local, "UnrealEngine", "Common", "UnrealTrace"), "Unreal Insights trace store"),
            (os.path.join(local, "UnrealEngine", "Common", "DerivedDataCache"), "Unreal DerivedDataCache"),
            (os.path.join(local, "Comfy-Desktop"), "ComfyUI Desktop shared data/models"),
            (os.path.join(home, ".ollama"), "Ollama local model store"),
            (os.path.join(home, ".cache"), "User .cache (HuggingFace, pip, torch, tools)"),
            (os.path.join(home, ".cache", "huggingface"), "HuggingFace model/dataset cache"),
            (os.path.join(home, ".cache", "torch"), "PyTorch cache"),
            (os.path.join(home, ".cache", "uv"), "uv Python package cache"),
            (os.path.join(local, "pip", "Cache"), "pip wheel/http cache"),
            (os.path.join(local, "uv", "cache"), "uv package cache (AppData)"),
            (os.path.join(local, "npm-cache"), "npm package cache"),
            (os.path.join(roaming, "npm-cache"), "npm cache (Roaming)"),
            (os.path.join(local, "pnpm"), "pnpm store/cache"),
            (os.path.join(local, "NuGet"), "NuGet package cache"),
            (os.path.join(local, "ms-playwright"), "Playwright browser binaries"),
            (os.path.join(home, ".cargo", "registry"), "Rust Cargo registry cache"),
            (os.path.join(local, "NVIDIA", "DXCache"), "NVIDIA DirectX shader cache"),
            (os.path.join(local, "D3DSCache"), "Direct3D shader cache"),
            (os.path.join(local, "Docker"), "Docker Desktop virtual disk/data"),
            (os.path.join(home, ".sicode", "models"), "SiCode downloaded local models"),
            (os.path.join(home, "Downloads"), "User Downloads"),
        ]
    norm_root = os.path.normcase(root)
    prefix = norm_root if norm_root.endswith(os.sep) else norm_root + os.sep
    out = []
    seen = set()
    for p, label in candidates:
        ap = os.path.abspath(p)
        nc = os.path.normcase(ap)
        if nc in seen:
            continue
        if nc == norm_root or nc.startswith(prefix):
            seen.add(nc)
            out.append((ap, label))
    return out


def _depth_from_root(root, path):
    rel = os.path.relpath(path, root)
    if rel == ".":
        return 0
    return rel.count(os.sep) + 1


def scan_disk(path="", max_depth=3, top_n=20, timeout=45, workspace_root=None, should_stop=lambda: False):
    """Scan local drive/folder sizes, largest files, caches, and RAM/VRAM/virtual-memory usage (read-only)."""
    target = resolve_scan_target(path, workspace_root=workspace_root)
    max_depth = max(1, min(5, int(max_depth)))
    top_n = max(5, min(50, int(top_n)))
    timeout = max(5, min(180, int(timeout)))

    if os.path.isfile(target):
        st = os.stat(target)
        attrs = getattr(st, "st_file_attributes", 0)
        alloc = _allocated_size(target, st.st_size, attrs)
        usage = shutil.disk_usage(os.path.dirname(target) or target)
        return (
            f"File: {target}\n"
            f"Allocated size: {fmt_bytes(alloc)} (logical: {fmt_bytes(st.st_size)})\n"
            f"Modified: {datetime.fromtimestamp(st.st_mtime).strftime('%Y-%m-%d %H:%M')}\n"
            f"Volume free: {fmt_bytes(usage.free)} of {fmt_bytes(usage.total)}"
        )

    t0 = time.monotonic()
    deadline = t0 + timeout
    usage = shutil.disk_usage(target)
    drive, tail = os.path.splitdrive(target)
    is_drive_root = tail in ("\\", "/")
    track_depth = max(max_depth, 7 if is_drive_root else max_depth + 2)

    q = queue.SimpleQueue()
    q.put((target, ()))
    queued = 1
    active = 0
    lock = threading.Lock()
    done = threading.Event()
    timed_out = False
    stopped = False

    agg = {}         # normcase_path -> [display_path, bytes, files, depth]
    root_files = []  # (alloc_bytes, logical_bytes, mtime, path)
    top_heap = []    # min-heap of (alloc_bytes, logical_bytes, mtime, path)
    total_bytes = 0
    total_files = 0
    total_dirs = 0
    denied_count = 0
    denied_samples = []

    def worker():
        nonlocal queued, active, timed_out, stopped, total_bytes, total_files, total_dirs, denied_count
        local_agg = {}
        local_root_files = []
        local_heap = []
        local_bytes = 0
        local_files = 0
        local_dirs = 0
        local_denied = 0
        local_denied_samples = []
        local_stack = []

        while not done.is_set():
            if should_stop():
                stopped = True
                done.set()
                break
            if time.monotonic() >= deadline:
                timed_out = True
                done.set()
                break
            if local_stack:
                d, buckets = local_stack.pop()
            else:
                try:
                    d, buckets = q.get(timeout=0.025)
                except queue.Empty:
                    continue
                with lock:
                    queued -= 1
                    active += 1

            steps = 0
            while True:
                steps += 1
                if (steps & 31) == 0:
                    if should_stop():
                        stopped = True
                        done.set()
                        with lock:
                            active -= 1
                        break
                    if time.monotonic() >= deadline:
                        timed_out = True
                        done.set()
                        with lock:
                            active -= 1
                        break

                dir_bytes = 0
                dir_files = 0
                subs = []
                is_root_dir = len(buckets) == 0
                try:
                    with os.scandir(d) as it:
                        local_dirs += 1
                        for entry in it:
                            try:
                                st = entry.stat(follow_symlinks=False)
                            except OSError:
                                continue
                            attrs = getattr(st, "st_file_attributes", 0)
                            if attrs & REPARSE_ATTR:
                                continue
                            mode = st.st_mode
                            if stat.S_ISDIR(mode):
                                sub = entry.path
                                nb = buckets + (sub,) if len(buckets) < track_depth else buckets
                                subs.append((sub, nb))
                            elif stat.S_ISREG(mode):
                                logical = st.st_size
                                alloc = _allocated_size(entry.path, logical, attrs)
                                dir_bytes += alloc
                                dir_files += 1
                                item = (alloc, logical, st.st_mtime, entry.path)
                                if is_root_dir:
                                    local_root_files.append(item)
                                if len(local_heap) < top_n:
                                    heapq.heappush(local_heap, item)
                                elif alloc > local_heap[0][0]:
                                    heapq.heapreplace(local_heap, item)
                except PermissionError:
                    local_denied += 1
                    if len(local_denied_samples) < 4:
                        local_denied_samples.append(d)
                except OSError:
                    pass

                if dir_bytes or dir_files:
                    local_bytes += dir_bytes
                    local_files += dir_files
                    for depth_idx, bpath in enumerate(buckets, 1):
                        key = os.path.normcase(bpath)
                        rec = local_agg.get(key)
                        if rec is not None:
                            rec[1] += dir_bytes
                            rec[2] += dir_files
                        else:
                            local_agg[key] = [bpath, dir_bytes, dir_files, depth_idx]

                if subs:
                    local_stack.extend(subs)
                if queued < 32 and len(local_stack) > 1 and not done.is_set():
                    split = max(1, len(local_stack) // 2)
                    share = local_stack[:split]
                    del local_stack[:split]
                    with lock:
                        queued += len(share)
                    for item in share:
                        q.put(item)

                if local_stack and not done.is_set():
                    d, buckets = local_stack.pop()
                else:
                    with lock:
                        active -= 1
                        if active == 0 and queued == 0:
                            done.set()
                    break

        with lock:
            total_bytes += local_bytes
            total_files += local_files
            total_dirs += local_dirs
            denied_count += local_denied
            for sample in local_denied_samples:
                if len(denied_samples) < 8:
                    denied_samples.append(sample)
            root_files.extend(local_root_files)
            for key, (bpath, bsz, bcnt, d_idx) in local_agg.items():
                rec = agg.get(key)
                if rec is not None:
                    rec[1] += bsz
                    rec[2] += bcnt
                else:
                    agg[key] = [bpath, bsz, bcnt, d_idx]
            for item in local_heap:
                if len(top_heap) < top_n:
                    heapq.heappush(top_heap, item)
                elif item[0] > top_heap[0][0]:
                    heapq.heapreplace(top_heap, item)

    n_workers = min(16, max(4, (os.cpu_count() or 8)))
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(n_workers)]
    for t in threads:
        t.start()
    done.wait(timeout + 1.0)
    done.set()
    for t in threads:
        t.join(timeout=1.0)
    if stopped or should_stop():
        raise KeyboardInterrupt

    elapsed = time.monotonic() - t0
    pct_used = (100.0 * usage.used / usage.total) if usage.total else 0.0
    lines = [
        f"=== Read-Only Disk & Memory Scan: {target} ===",
        f"Volume capacity : {fmt_bytes(usage.total)} total | {fmt_bytes(usage.used)} used ({pct_used:.1f}%) | "
        f"{fmt_bytes(usage.free)} free ({100.0 - pct_used:.1f}%)",
        f"Scanned scope   : {fmt_bytes(total_bytes)} across {total_files:,} files in {total_dirs:,} folders "
        f"({elapsed:.1f}s{', PARTIAL: reached timeout budget' if timed_out else ', complete'})",
    ]
    if denied_count:
        sample_txt = ", ".join(denied_samples[:4])
        lines.append(f"Protected dirs  : {denied_count} OS-protected folder(s) skipped (e.g. {sample_txt})")

    # System RAM, GPU VRAM, and root virtual-memory / hibernation files
    mem_parts = []
    ram = sysinfo.ram()
    if ram:
        mem_parts.append(f"Physical RAM {fmt_bytes(ram[0])} / {fmt_bytes(ram[1])} in use ({100.0 * ram[0] / max(1, ram[1]):.1f}%)")
    vram = sysinfo.vram()
    if vram:
        mem_parts.append(f"GPU VRAM {fmt_bytes(vram[0])} / {fmt_bytes(vram[1])} in use")
    if mem_parts:
        lines.append("System memory   : " + " | ".join(mem_parts))

    vm_names = {"hiberfil.sys": "Windows hibernation image (disable via `powercfg /h off` if hibernation unused, or shrink via `powercfg /h /type reduced`)",
                "pagefile.sys": "Windows virtual memory pagefile (configured in System Properties -> Performance -> Virtual Memory)",
                "swapfile.sys": "Windows UWP/modern app swapfile"}
    vm_files = [item for item in sorted(root_files, reverse=True) if os.path.basename(item[3]).lower() in vm_names]
    if vm_files:
        vm_total = sum(x[0] for x in vm_files)
        lines.append(f"\n--- Virtual Memory & Hibernation Files on Drive Root ({fmt_bytes(vm_total)}) ---")
        for alloc, _, _, fpath in vm_files:
            note = vm_names.get(os.path.basename(fpath).lower(), "")
            lines.append(f"  {fmt_bytes(alloc):>11}  {fpath}  — {note}")

    # Top immediate children (depth 1)
    d1 = [rec for rec in agg.values() if rec[3] == 1 and rec[1] > 0]
    d1.sort(key=lambda r: r[1], reverse=True)
    other_root_files = [item for item in sorted(root_files, reverse=True)
                        if os.path.basename(item[3]).lower() not in vm_names and item[0] >= 10 * 1024 * 1024]
    if d1 or other_root_files:
        lines.append(f"\n--- Top Immediate Folders in {target} ---")
        denom = max(1, usage.used if is_drive_root else total_bytes)
        for bpath, bsz, bcnt, _ in d1[:top_n]:
            lines.append(f"  {fmt_bytes(bsz):>11}  ({100.0 * bsz / denom:5.1f}%, {bcnt:>8,} files)  {bpath}")
        for alloc, _, _, fpath in other_root_files[:5]:
            lines.append(f"  {fmt_bytes(alloc):>11}  ({100.0 * alloc / denom:5.1f}%,     file)  {fpath}")

    # Deeper directory breakdown (depths 2..max_depth), skipping near-identical single-child wrappers
    if max_depth >= 2:
        deeper = [rec for rec in agg.values() if 2 <= rec[3] <= max_depth and rec[1] >= 128 * 1024 * 1024]
        deeper.sort(key=lambda r: r[1], reverse=True)
        filtered = []
        for rec in deeper:
            bpath, bsz, _, d_idx = rec
            # If a child in `agg` at d_idx+1<=max_depth accounts for >=92% of this folder, prefer showing its children
            prefix = os.path.normcase(bpath) + os.sep
            dominated = any(
                c[3] == d_idx + 1 and c[3] <= max_depth and os.path.normcase(c[0]).startswith(prefix) and c[1] >= 0.92 * bsz
                for c in deeper[:60]
            )
            if not dominated:
                filtered.append(rec)
            if len(filtered) >= top_n:
                break
        if filtered:
            lines.append(f"\n--- Largest Subdirectories (depth 2..{max_depth}) ---")
            for bpath, bsz, bcnt, _ in filtered:
                lines.append(f"  {fmt_bytes(bsz):>11}  ({bcnt:>8,} files)  {bpath}")

    # Known cache / temp / reclaimable hotspots
    hotspots = []
    for hpath, label in _known_hotspot_candidates(target):
        rec = agg.get(os.path.normcase(hpath))
        if rec and rec[1] >= 64 * 1024 * 1024:
            hotspots.append((rec[1], rec[2], rec[0], label))
    hotspots.sort(reverse=True)
    if hotspots:
        lines.append("\n--- Known Cache, Temp, Trace & Download Hotspots (>= 64 MiB) ---")
        for bsz, bcnt, bpath, label in hotspots[:20]:
            lines.append(f"  {fmt_bytes(bsz):>11}  ({bcnt:>7,} files)  {bpath}  [{label}]")

    # Top individual largest files
    largest_files = sorted(top_heap, reverse=True)
    if largest_files:
        lines.append(f"\n--- Top {len(largest_files)} Largest Individual Files ---")
        for alloc, logical, mtime, fpath in largest_files:
            day = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d")
            extra = f" (logical {fmt_bytes(logical)})" if abs(logical - alloc) > 64 * 1024 * 1024 else ""
            lines.append(f"  {fmt_bytes(alloc):>11}  {day}  {fpath}{extra}")

    return "\n".join(lines)
