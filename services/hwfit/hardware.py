import os
import platform
import re
import subprocess
import time

CACHE_TTL = 1800  # 30 min — hardware rarely changes; use the Rescan button to force a re-probe


_remote_host = None  # set by detect_system(host=...)
_remote_port = None  # set by detect_system(ssh_port=...)
_remote_platform = None  # set by detect_system(platform=...): "windows", "linux", "termux"
_last_gpu_error = None  # set by _detect_nvidia() when nvidia-smi errors (driver mismatch, etc.)


def _run(cmd):
    try:
        if _remote_host:
            # Run command on remote host via SSH
            if isinstance(cmd, list):
                cmd_str = " ".join(cmd)
            else:
                cmd_str = cmd
            ssh_cmd = ["ssh", "-o", "ConnectTimeout=5", "-o", "StrictHostKeyChecking=no"]
            if _remote_port and _remote_port != "22":
                ssh_cmd += ["-p", _remote_port]
            ssh_cmd += [_remote_host, cmd_str]
            r = subprocess.run(
                ssh_cmd,
                capture_output=True, text=True, timeout=15,
            )
        else:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            return r.stdout.strip()
    except Exception:
        pass
    return None


def _group_gpus(gpus):
    """Group identical GPUs by (name, rounded VRAM).

    vLLM tensor-parallel only works across IDENTICAL GPUs, so a mixed box must
    be split into homogeneous pools. Each group carries the device indices so a
    serve command can pin CUDA_VISIBLE_DEVICES to exactly one pool. Biggest pool
    (by total VRAM) first — that's the sensible auto-default serving target.
    """
    groups = {}
    order = []
    for g in gpus:
        key = (g["name"], round(g["vram_gb"]))
        if key not in groups:
            groups[key] = {
                "name": g["name"],
                "vram_each": round(g["vram_gb"], 1),
                "count": 0,
                "indices": [],
            }
            order.append(key)
        groups[key]["count"] += 1
        groups[key]["indices"].append(g.get("index"))
    out = []
    for key in order:
        grp = groups[key]
        grp["vram_total"] = round(grp["vram_each"] * grp["count"], 1)
        out.append(grp)
    out.sort(key=lambda x: x["vram_total"], reverse=True)
    return out


def _detect_nvidia():
    global _last_gpu_error
    _last_gpu_error = None
    out = _run(["nvidia-smi", "--query-gpu=memory.total,name", "--format=csv,noheader,nounits"])
    # Remote fallback: a non-interactive SSH shell often has a minimal PATH
    # that omits where nvidia-smi lives (/usr/bin, /usr/local/cuda/bin), so the
    # first call silently returns nothing → "No GPU" on hosts that DO have GPUs.
    # Retry through a login shell with the common CUDA bin dirs on PATH.
    if not out and _remote_host:
        out = _run(
            "bash -lc 'export PATH=\"$PATH:/usr/bin:/usr/local/bin:/usr/local/cuda/bin\"; "
            "nvidia-smi --query-gpu=memory.total,name --format=csv,noheader,nounits'"
        )
    # Last resort: call nvidia-smi by absolute path. Some hosts have a login
    # shell that isn't bash (or a profile that errors), so the bash -lc retry
    # above still comes back empty even though the binary is right there.
    if not out and _remote_host:
        for _p in ("/usr/bin/nvidia-smi", "/usr/local/bin/nvidia-smi", "/usr/local/cuda/bin/nvidia-smi"):
            out = _run(f"{_p} --query-gpu=memory.total,name --format=csv,noheader,nounits")
            if out:
                break
    if not out:
        return None

    # nvidia-smi present but unable to talk to the driver (e.g. it was updated
    # without a reboot). It prints an error and no GPU rows — surface that as a
    # driver error rather than the misleading "No GPU".
    _low = out.lower()
    if ("nvml" in _low or "driver/library version mismatch" in _low
            or "couldn't communicate" in _low or "no devices were found" in _low
            or "failed to initialize" in _low):
        _last_gpu_error = out.strip().split("\n")[0][:140] or "NVIDIA driver error"
        return None

    gpus = []
    # nvidia-smi lists GPUs in index order (0,1,2,...), so the row position is
    # the CUDA device index we'd pass to CUDA_VISIBLE_DEVICES.
    for idx, line in enumerate(out.strip().split("\n")):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            try:
                vram_mb = float(parts[0])
                gpus.append({"index": idx, "name": parts[1], "vram_gb": vram_mb / 1024.0})
            except ValueError:
                continue

    if not gpus:
        return None
    total_vram = sum(g["vram_gb"] for g in gpus)
    groups = _group_gpus(gpus)
    return {
        "gpu_name": gpus[0]["name"],
        "gpu_vram_gb": round(total_vram, 1),
        "gpu_count": len(gpus),
        "gpus": gpus,
        "gpu_groups": groups,
        "homogeneous": len(groups) <= 1,
        "backend": "cuda",
    }


def _detect_amd():
    """Detect AMD GPUs. Handles both discrete cards (with mem_info_vram_total)
    and APUs / unified-memory SoCs like Strix Halo (which expose
    mem_info_vis_vram_total instead, or only mem_info_gtt_total)."""
    def _read(path):
        if _remote_host:
            val = _run(["cat", path])
            return val.strip() if val else None
        try:
            with open(path) as f:
                return f.read().strip()
        except Exception:
            return None

    def _list_drm_cards():
        if _remote_host:
            out = _run(["ls", "/sys/class/drm"])
            if not out:
                return []
            return [e for e in out.split() if e.startswith("card") and "-" not in e]
        try:
            return [e for e in os.listdir("/sys/class/drm") if e.startswith("card") and "-" not in e]
        except Exception:
            return []

    try:
        cards = []
        is_apu = False
        for _cidx, entry in enumerate(_list_drm_cards()):
            base = f"/sys/class/drm/{entry}/device"
            vendor = _read(f"{base}/vendor")
            if vendor != "0x1002":
                continue
            # Discrete cards usually report real VRAM in mem_info_vram_total,
            # while some AMD APUs / Docker views expose a tiny vram_total and
            # the usable pool in vis_vram_total. Use the larger of those two;
            # only fall back to GTT if neither VRAM field is available.
            vram_raw = _read(f"{base}/mem_info_vram_total")
            vis_raw = _read(f"{base}/mem_info_vis_vram_total")
            gtt_raw = _read(f"{base}/mem_info_gtt_total")
            vram_val = int(vram_raw) if vram_raw and vram_raw.isdigit() else 0
            vis_val = int(vis_raw) if vis_raw and vis_raw.isdigit() else 0
            gtt_val = int(gtt_raw) if gtt_raw and gtt_raw.isdigit() else 0
            vram_bytes = max(vram_val, vis_val)
            if vram_bytes <= 0:
                vram_bytes = gtt_val
            if vis_val and vis_val >= vram_val:
                is_apu = True
            if vram_bytes <= 0:
                continue
            name = _read(f"{base}/product_name") or f"AMD GPU ({entry})"
            cards.append({"index": _cidx, "name": name, "vram_gb": vram_bytes / (1024**3)})

        if not cards:
            return None
        total_vram = sum(c["vram_gb"] for c in cards)
        groups = _group_gpus(cards)
        # NOTE: for APUs with BIOS UMA carveout (e.g. Strix Halo), vis_vram_total
        # is the real usable GPU memory — it's physically backed but reserved
        # by BIOS so it doesn't appear in /proc/meminfo. Don't cap it at system
        # RAM: the two pools are separate from the OS's perspective.
        return {
            "gpu_name": cards[0]["name"],
            "gpu_vram_gb": round(total_vram, 1),
            "gpu_count": len(cards),
            "gpus": cards,
            "gpu_groups": groups,
            "homogeneous": len(groups) <= 1,
            "backend": "rocm",
            "unified_memory": is_apu,
        }
    except Exception:
        return None


def _read_file(path):
    """Read a file, locally or via SSH."""
    if _remote_host:
        return _run(["cat", path])
    try:
        with open(path) as f:
            return f.read()
    except Exception:
        return None


def _parse_meminfo():
    """Parse /proc/meminfo into a dict of key -> KB values."""
    text = _read_file("/proc/meminfo")
    if not text:
        return {}
    result = {}
    for line in text.split("\n"):
        if ":" in line:
            key, val = line.split(":", 1)
            parts = val.strip().split()
            if parts:
                try:
                    result[key.strip()] = int(parts[0])
                except ValueError:
                    pass
    return result


def _get_ram_gb():
    meminfo = _parse_meminfo()
    if "MemTotal" in meminfo:
        return meminfo["MemTotal"] / (1024**2)

    if not _remote_host:
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages and page_size:
                return (pages * page_size) / (1024**3)
        except Exception:
            pass
    return 0.0


def _get_available_ram_gb():
    meminfo = _parse_meminfo()
    if "MemAvailable" in meminfo:
        return meminfo["MemAvailable"] / (1024**2)
    return _get_ram_gb() * 0.7


def _get_cpu_name():
    text = _read_file("/proc/cpuinfo")
    if text:
        for line in text.split("\n"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()

    if not _remote_host:
        return platform.processor() or "unknown"
    return "unknown"


def _get_cpu_count():
    if _remote_host:
        out = _run(["nproc"])
        if out:
            try:
                return int(out.strip())
            except ValueError:
                pass
        # fallback: count "processor" lines in /proc/cpuinfo
        text = _read_file("/proc/cpuinfo")
        if text:
            return sum(1 for line in text.split("\n") if line.startswith("processor"))
    return os.cpu_count() or 1


# ── Device classification, memory bandwidth, environment advisories ──
#
# The fit model historically assumed "CPU + discrete GPU": a small fast VRAM
# pool and a large slow RAM pool. Unified-memory APUs (AMD Strix Halo, Apple
# Silicon, newer Ryzen/Core-Ultra mobile) break that — there is ONE physical
# memory pool the iGPU shares with the CPU, so model *size* is bounded by total
# RAM and *speed* is bounded by memory bandwidth, not a VRAM SKU. We classify
# the device and attach the bandwidth so the ranker (and the UI) can reason in
# the right model instead of mislabeling an APU as a plain CPU box.

# Approximate unified-memory bandwidth (GB/s), keyed by a CPU/Apple-chip name
# substring. Discrete-GPU bandwidth lives in fit.GPU_BANDWIDTH (keyed by SKU);
# this table is specifically for the shared memory bus of APUs/SoCs.
UNIFIED_MEMORY_BANDWIDTH = {
    # AMD Strix Halo (Ryzen AI MAX 300 / Radeon 8060S/8050S) — 256-bit LPDDR5X-8000
    "ryzen ai max": 256,
    # AMD Strix Point (Ryzen AI 9/7/5 HX/365) — 128-bit LPDDR5X-7500
    "ryzen ai 9": 128, "ryzen ai 7": 128, "ryzen ai 5": 120,
    # Apple Silicon — by chip tier (only consulted when the name contains "apple")
    "m4 max": 546, "m4 pro": 273, "m4": 120,
    "m3 ultra": 819, "m3 max": 400, "m3 pro": 150, "m3": 100,
    "m2 ultra": 800, "m2 max": 400, "m2 pro": 200, "m2": 100,
    "m1 ultra": 800, "m1 max": 400, "m1 pro": 200, "m1": 68,
}

# CPU-name signatures of unified-memory APUs. A constrained container/VM may not
# expose the iGPU at all, but the CPU name still passes through /proc/cpuinfo —
# so we can recognize the machine class and advise correctly regardless.
_APU_CPU_SIGNATURES = ("ryzen ai max", "ryzen ai 9", "ryzen ai 7", "ryzen ai 5", "apple m")

# Generic system-memory bandwidth fallback (GB/s) for an unrecognized APU/CPU —
# still far better for predicting decode tok/s than a params-only guess.
_GENERIC_DDR5_BW = 76.8  # dual-channel DDR5-4800


def _memory_bandwidth_from_dmi():
    """Compute memory bandwidth (GB/s) and total RAM (GB) from SMBIOS/DMI memory
    geometry — the universal physics, no chip allowlist:

        bandwidth = speed(MT/s) × Σ(Data Width bits over populated modules) ÷ 8

    e.g. 8 × 32-bit LPDDR5X-8000 → 8000 × 256 ÷ 8 = 256 GB/s. Reads `dmidecode
    -t memory` (Linux; needs root) via _run, so it also works over SSH. Returns
    (bandwidth_gbs, total_ram_gb); either may be None if unavailable."""
    out = _run(["dmidecode", "-t", "memory"])
    if not out or "Memory Device" not in out:
        return None, None
    total_width = 0
    total_gb = 0.0
    speed = 0
    # dmidecode prints one block per slot; split on the type header.
    for blk in out.split("Memory Device")[1:]:
        size_gb = 0.0
        dw = 0
        spd = 0
        cfg = 0
        for raw in blk.split("\n"):
            line = raw.strip()
            if line.startswith("Size:"):
                v = line.split(":", 1)[1].strip()
                m = re.match(r"([\d.]+)\s*(MB|GB|TB)", v, re.I)
                if m:
                    n = float(m.group(1))
                    u = m.group(2).upper()
                    size_gb = n * (1.0 if u == "GB" else (1 / 1024.0 if u == "MB" else 1024.0))
            elif line.startswith("Data Width:"):
                m = re.search(r"(\d+)", line)
                dw = int(m.group(1)) if m else 0
            elif line.startswith("Configured Memory Speed:") or line.startswith("Configured Clock Speed:"):
                m = re.search(r"(\d+)", line)
                cfg = int(m.group(1)) if m else 0
            elif line.startswith("Speed:"):
                m = re.search(r"(\d+)", line)
                spd = int(m.group(1)) if m else 0
        if size_gb > 0 and dw > 0:
            total_width += dw
            total_gb += size_gb
            s = cfg or spd
            if s > speed:
                speed = s  # assume a uniform clock; take the highest valid rating
    bw = round(speed * total_width / 8 / 1000.0, 1) if (speed and total_width) else None
    return bw, (round(total_gb, 1) if total_gb else None)


def _lookup_unified_bandwidth(cpu_name):
    if not cpu_name:
        return None
    cn = cpu_name.lower()
    if "apple" in cn:
        for key in ("m4 max", "m4 pro", "m3 ultra", "m3 max", "m3 pro",
                    "m2 ultra", "m2 max", "m2 pro", "m1 ultra", "m1 max", "m1 pro",
                    "m4", "m3", "m2", "m1"):
            if key in cn:
                return UNIFIED_MEMORY_BANDWIDTH[key]
        return None
    for key in ("ryzen ai max", "ryzen ai 9", "ryzen ai 7", "ryzen ai 5"):
        if key in cn:
            return UNIFIED_MEMORY_BANDWIDTH[key]
    return None


def _detect_environment():
    """Best-effort: are we inside Docker / WSL, and is a GPU render node present?
    Uses _read_file/_run so it also reflects the remote host when probing over
    SSH. Only the host actually being probed is described."""
    env = {"in_docker": False, "in_wsl": False, "gpu_dev_present": False}
    cgroup = _read_file("/proc/1/cgroup") or ""
    env["in_docker"] = (_read_file("/.dockerenv") is not None) or "docker" in cgroup or "containerd" in cgroup
    env["in_wsl"] = "microsoft" in (_read_file("/proc/version") or "").lower()
    if _remote_host:
        out = _run(["ls", "/dev/dri"]) or ""
        env["gpu_dev_present"] = "render" in out
    else:
        try:
            env["gpu_dev_present"] = any(e.startswith("render") for e in os.listdir("/dev/dri"))
        except Exception:
            env["gpu_dev_present"] = False
    return env


def _annotate_device(result, env):
    """Classify the device (discrete / unified / cpu), attach memory bandwidth,
    mark GPU accessibility, and build structured advisories. Purely additive —
    safe to call on any detect result. Does not alter existing fit fields."""
    if not isinstance(result, dict) or result.get("error"):
        return result
    env = env or {}
    cpu = (result.get("cpu_name") or "").lower()
    backend = (result.get("backend") or "").lower()
    has_gpu = bool(result.get("has_gpu"))
    # Bandwidth derived from WMI memory geometry by _detect_windows, if any.
    dmi_bw = result.pop("_dmi_bandwidth_gbs", None)

    is_apu_cpu = any(sig in cpu for sig in _APU_CPU_SIGNATURES) or "radeon" in cpu
    unified = bool(result.get("unified_memory")) or is_apu_cpu or backend in ("metal", "mps", "apple")

    if unified:
        device_class = "unified_memory"
    elif has_gpu and backend in ("cuda", "rocm"):
        device_class = "discrete_gpu"
    elif has_gpu:
        device_class = "discrete_gpu"
    else:
        device_class = "cpu"
    result["device_class"] = device_class
    if unified:
        result["unified_memory"] = True

    # Memory bandwidth is the decode-speed ceiling for unified-memory and CPU
    # inference. Only set it for those classes — a DISCRETE GPU's speed comes
    # from its VRAM bandwidth (fit._estimate_speed's GPU-SKU table), not system
    # RAM, so leaving it unset there preserves the correct discrete behavior.
    # Source order, most→least authoritative:
    #   1. DMI/SMBIOS memory geometry (speed × bus width) — universal, no allowlist
    #   2. the unified-APU chip-name table (nice when DMI is root-blocked)
    #   3. a generic DDR5 fallback
    if device_class in ("unified_memory", "cpu"):
        bw = dmi_bw or _memory_bandwidth_from_dmi()[0] \
            or _lookup_unified_bandwidth(result.get("cpu_name")) \
            or _GENERIC_DDR5_BW
        if bw:
            result["memory_bandwidth_gbs"] = round(float(bw), 1)

    result["gpu_accessible"] = bool(has_gpu)

    adv = []
    in_docker = env.get("in_docker")
    in_wsl = env.get("in_wsl")
    gpu_dev = env.get("gpu_dev_present")
    cpu_disp = result.get("cpu_name") or "This CPU"

    if device_class == "unified_memory" and not has_gpu:
        where = "this container" if in_docker else ("WSL" if in_wsl else "this environment")
        result["gpu_accessible"] = False
        adv.append({
            "level": "warning",
            "code": "igpu_not_visible",
            "title": f"Integrated GPU not visible from {where}",
            "detail": (
                f"{cpu_disp} is a unified-memory APU, but its GPU isn't exposed here"
                + ((" — no /dev/dri device is passed into the container") if in_docker and not gpu_dev else "")
                + ". In-container serving would be CPU-only. For full GPU speed, serve with a "
                "native app (LM Studio / Ollama) and point Odysseus at its endpoint, or pass "
                "the GPU through to the container."
            ),
        })

    if (in_wsl or in_docker) and result.get("total_ram_gb"):
        adv.append({
            "level": "info",
            "code": "ram_may_be_capped",
            "title": "Detected memory may be lower than the physical machine",
            "detail": (
                f"Only {result['total_ram_gb']} GB is visible here. WSL2/containers commonly "
                "expose a fraction of host RAM, and an APU's VRAM carveout is reserved "
                "separately. Use the manual hardware override to model the real machine."
            ),
        })

    if device_class == "unified_memory" and result.get("memory_bandwidth_gbs"):
        bwv = result["memory_bandwidth_gbs"]
        adv.append({
            "level": "info",
            "code": "unified_potential",
            "title": f"Unified-memory APU (~{bwv:g} GB/s)",
            "detail": (
                "Model size is bounded by total RAM (not a small VRAM pool) and speed by "
                f"memory bandwidth (~{bwv:g} GB/s). Larger models fit but run slower — choose "
                "the size for your target tok/s. Prefer the Vulkan backend for AMD iGPUs; "
                "ROCm on these parts (esp. in a container) is still immature."
            ),
        })

    if adv:
        result["advisories"] = adv
    return result


def _detect_windows():
    """Detect Windows hardware in a single SSH call using PowerShell."""
    # Single PowerShell command that gathers all hardware info at once
    ps_cmd = (
        "$r = @{}; "
        "$os = Get-CimInstance Win32_OperatingSystem; "
        "$r.ram_gb = [math]::Round($os.TotalVisibleMemorySize / 1048576, 1); "
        "$r.avail_gb = [math]::Round($os.FreePhysicalMemory / 1048576, 1); "
        "$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1; "
        "$r.cpu_name = $cpu.Name; "
        "$r.cpu_cores = (Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfLogicalProcessors -Sum).Sum; "
        "$r.arch = $cpu.AddressWidth; "
        # Memory bandwidth from SMBIOS geometry: speed(MT/s) × Σ(DataWidth bits) ÷ 8.
        # Universal — no chip allowlist. e.g. 8×32-bit @ 8000 MT/s → 256 GB/s.
        "try { "
        "  $mem = Get-CimInstance Win32_PhysicalMemory; "
        "  if ($mem) { "
        "    $spd = ($mem | Measure-Object -Property Speed -Maximum).Maximum; "
        "    $wid = ($mem | Measure-Object -Property DataWidth -Sum).Sum; "
        "    if ($spd -and $wid) { $r.mem_bw_gbs = [math]::Round($spd * $wid / 8 / 1000, 1) } "
        "  } "
        "} catch {}; "
        # GPU detection via nvidia-smi (fastest) or WMI fallback
        "try { "
        "  $nv = nvidia-smi --query-gpu=memory.total,name --format=csv,noheader,nounits 2>$null; "
        "  if ($LASTEXITCODE -eq 0 -and $nv) { "
        "    $gpus = @(); "
        "    foreach ($line in $nv -split \"`n\") { "
        "      $p = $line -split ','; "
        "      if ($p.Count -ge 2) { $gpus += @{name=$p[1].Trim(); vram_mb=[double]$p[0].Trim()} } "
        "    }; "
        "    $r.gpu_name = $gpus[0].name; "
        "    $r.gpu_vram_gb = [math]::Round(($gpus | Measure-Object -Property vram_mb -Sum).Sum / 1024, 1); "
        "    $r.gpu_count = $gpus.Count; "
        "    $r.gpu_backend = 'cuda'; "
        "  } "
        "} catch {}; "
        "if (-not $r.gpu_name) { "
        "  $wmiGpu = Get-CimInstance Win32_VideoController | Where-Object { $_.AdapterRAM -gt 0 } | Select-Object -First 1; "
        "  if ($wmiGpu) { "
        "    $r.gpu_name = $wmiGpu.Name; "
        "    $r.gpu_vram_gb = [math]::Round($wmiGpu.AdapterRAM / 1073741824, 1); "
        "    $r.gpu_count = 1; "
        "    $r.gpu_backend = 'cpu_x86'; "  # WMI doesn't tell us CUDA/ROCm
        "  } "
        "}; "
        "$r | ConvertTo-Json -Compress"
    )
    out = _run(f'powershell -Command "{ps_cmd}"')
    if not out:
        return None
    import json as _json
    try:
        d = _json.loads(out)
        result = {
            "total_ram_gb": d.get("ram_gb", 0),
            "available_ram_gb": d.get("avail_gb", 0),
            "cpu_cores": d.get("cpu_cores", 1),
            "cpu_name": d.get("cpu_name", "unknown"),
            "has_gpu": bool(d.get("gpu_name")),
            "gpu_name": d.get("gpu_name"),
            "gpu_vram_gb": d.get("gpu_vram_gb"),
            "gpu_count": d.get("gpu_count", 0),
            "backend": d.get("gpu_backend", "cpu_x86"),
            # Stashed for _annotate_device, which decides whether to use it
            # (unified/CPU) or ignore it (discrete GPU uses VRAM bandwidth).
            "_dmi_bandwidth_gbs": d.get("mem_bw_gbs"),
        }
        # PowerShell only reports aggregate GPU info, not per-card detail, so we
        # can't tell a mixed box from a uniform one here — assume one homogeneous
        # pool spanning all reported GPUs (the common Windows case).
        _n = result["gpu_count"] or 0
        if result["has_gpu"] and _n > 0:
            _each = round((result["gpu_vram_gb"] or 0) / _n, 1)
            result["gpus"] = [
                {"index": i, "name": result["gpu_name"], "vram_gb": _each} for i in range(_n)
            ]
            result["gpu_groups"] = [{
                "name": result["gpu_name"],
                "vram_each": _each,
                "count": _n,
                "indices": list(range(_n)),
                "vram_total": result["gpu_vram_gb"],
            }]
            result["homogeneous"] = True
        return result
    except Exception:
        return None


_cache_by_host = {}  # host -> (timestamp, result)


def detect_system(host="", ssh_port="", platform="", fresh=False):
    """Detect system hardware: RAM, CPU, GPU. Cached per host (hardware rarely
    changes, and probing a remote host over SSH is slow). Pass fresh=True to
    bypass the cache and re-probe (the "Rescan" button).
    If host is set (e.g. 'user@server'), runs detection commands over SSH.
    platform: "windows", "linux", "termux", or "" (auto-detect).
    """
    global _remote_host, _remote_port, _remote_platform

    cache_key = host or "_local"
    now = time.time()
    if not fresh and cache_key in _cache_by_host:
        ts, cached = _cache_by_host[cache_key]
        if (now - ts) < CACHE_TTL:
            return cached

    _remote_host = host or None
    _remote_port = ssh_port or None
    _remote_platform = platform or None

    # Windows: single PowerShell command for all hardware info
    if _remote_platform == "windows" and _remote_host:
        result = _detect_windows()
        if result:
            # Windows host: classify by CPU/GPU name + bandwidth. Skip the
            # Linux env probe (Docker/WSL/dri checks don't apply over there).
            result = _annotate_device(result, {})
            _remote_host = None
            _remote_platform = None
            _cache_by_host[cache_key] = (now, result)
            return result
        # If Windows detection failed, return error
        result = {"error": f"Cannot connect to {host}", "host": host}
        _remote_host = None
        _remote_platform = None
        _cache_by_host[cache_key] = (now, result)
        return result

    # Linux/Termux: existing multi-command detection
    total_ram = round(_get_ram_gb(), 1)
    # If remote host returns 0 RAM, connection likely failed
    if _remote_host and total_ram <= 0:
        result = {"error": f"Cannot connect to {host}", "host": host}
        _cache_by_host[cache_key] = (now, result)
        _remote_host = None
        _remote_platform = None
        return result
    available_ram = round(_get_available_ram_gb(), 1)
    cpu_cores = _get_cpu_count()
    cpu_name = _get_cpu_name()

    gpu_info = _detect_nvidia() or _detect_amd()

    if gpu_info:
        result = {
            "total_ram_gb": total_ram,
            "available_ram_gb": available_ram,
            "cpu_cores": cpu_cores,
            "cpu_name": cpu_name,
            "has_gpu": True,
            "gpu_name": gpu_info["gpu_name"],
            "gpu_vram_gb": gpu_info["gpu_vram_gb"],
            "gpu_count": gpu_info["gpu_count"],
            "gpus": gpu_info.get("gpus", []),
            "gpu_groups": gpu_info.get("gpu_groups", []),
            "homogeneous": gpu_info.get("homogeneous", True),
            "backend": gpu_info["backend"],
        }
    else:
        if _remote_host:
            arch_out = _run(["uname", "-m"]) or ""
        else:
            import platform as _platform
            arch_out = _platform.machine().lower()
        backend = "cpu_arm" if "aarch64" in arch_out or "arm" in arch_out else "cpu_x86"
        result = {
            "total_ram_gb": total_ram,
            "available_ram_gb": available_ram,
            "cpu_cores": cpu_cores,
            "cpu_name": cpu_name,
            "has_gpu": False,
            "gpu_name": None,
            "gpu_vram_gb": None,
            "gpu_count": 0,
            "backend": backend,
            # Set when nvidia-smi exists but failed (e.g. driver/library
            # version mismatch) — lets the UI say "GPU driver error" instead
            # of the misleading "No GPU".
            "gpu_error": _last_gpu_error,
        }

    # Classify the device + attach bandwidth/advisories while we still know
    # whether this was a remote probe (env detection follows _remote_host).
    result = _annotate_device(result, _detect_environment())

    _remote_host = None
    _remote_platform = None
    _cache_by_host[cache_key] = (now, result)
    return result
