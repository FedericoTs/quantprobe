"""quantprobe calibrate - measure THIS machine's constants instead of assuming ours.

Why this command exists: every constant this tool ships was measured on one reference box, and
pre-registration #59 proved that even on that box, fitted constants do not transfer across
models - let alone across machines. The law FORMS travel; the numbers do not. So on your
machine the honest move is to measure, not assume.

What it measures (each value tagged, nothing sent anywhere):
  [measured] RAM stream bandwidth   - a real sequential read, the pattern CPU decode is bound by.
                                      Spec-sheet MT/s overstates what decode gets by 30-60%.
  [measured] disk sequential read   - only with --model FILE (reads the file's tail region).
  [measured] GPU clock health       - idle + max clocks now; sustained-under-load if an anchor
                                      runs. Catches the STUCK BOOST STATE failure mode we
                                      diagnosed on the reference box (SM locked ~18% low at cool
                                      temps after hours of GPU churn; only a reboot clears it -
                                      pre-registrations #60/#61).
  [measured] pure-CPU anchor        - only with --model: llama-bench -ngl 0 on your file, stored
                                      as a reference point for plan's predicted-vs-measured line.

Results persist to ~/.quantprobe/calibration.json. `plan` (and everything built on it) uses the
measured RAM/disk numbers automatically whenever it would otherwise auto-detect, and labels them
[calibrated] instead of [table]/[default]. Delete the file to go back to detection.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import threading
import time

from .spec import gguf_size as _gguf_size  # split-GGUF-aware size (issue #1)

CAL_DIR = os.path.join(os.path.expanduser("~"), ".quantprobe")
CAL_PATH = os.path.join(CAL_DIR, "calibration.json")
STALE_DAYS = 60  # hardware does not drift, but drivers and RAM configs do


def _run(cmd, timeout=30):
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, check=False, timeout=timeout
        ).stdout
    except Exception:
        return ""


def measure_ram_stream(gb=1.0, passes=3):
    """Sequential read bandwidth of main memory, GB/s. Best of `passes`.

    numpy sum over a float32 array bigger than any cache: the same access pattern the CPU
    expert path is bound by. Falls back to None (with the reason) if numpy is missing or
    allocation fails - a partial calibration is still a calibration.
    """
    try:
        import numpy as np
    except ImportError:
        return None, "numpy not installed - RAM stream skipped (pip install numpy)"
    n = int(gb * 1e9 / 4)
    try:
        a = np.ones(n, dtype=np.float32)
    except MemoryError:
        return None, f"could not allocate {gb:g} GB - RAM stream skipped"
    # int64-view max, not float sum: float reductions in numpy can be COMPUTE-bound (measured
    # 9.3 GB/s on the reference box where the memory delivers 26) and would silently calibrate
    # numpy's ALU instead of the memory bus. Integer max is one SIMD pass, one read per byte -
    # it reproduces the reference box's independently measured 26.1 GB/s stream.
    v = a.view(np.int64)
    best = 0.0
    for _ in range(passes):
        t0 = time.perf_counter()
        v.max()
        dt = time.perf_counter() - t0
        best = max(best, (n * 4) / 1e9 / dt)
    del a
    return round(best, 2), None


def gpu_state_nvidia():
    """Current + max clocks and temperature via nvidia-smi; None if no NVIDIA GPU."""
    out = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,clocks.sm,clocks.max.sm,clocks.mem,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    line = out.strip().splitlines()[0] if out.strip() else ""
    if "," not in line:
        return None
    try:
        name, sm, sm_max, mem, temp = [v.strip() for v in line.rsplit(",", 4)]
        return {
            "name": name,
            "sm": int(sm),
            "sm_max": int(sm_max),
            "mem": int(mem),
            "temp": int(temp),
        }
    except ValueError:
        return None


def gpu_state_amd():
    """Current + max clocks and temperature via rocm-smi; None if no AMD GPU.

    Returns the same dict shape as gpu_state_nvidia so ClockSampler, boost_verdict,
    cal_id, and drift_vs all stay untouched.
    """
    from .detect import _rocm_state

    state = _rocm_state()
    if not state:
        return None
    d = state[0]
    return {
        "name": d["name"],
        "sm": d["sclk"],
        "sm_max": d["sclk_max"],
        "mem": d["mclk"],
        "temp": d["temp"],
    }


def gpu_state():
    """Current + max clocks and temperature — NVIDIA first, AMD fallback."""
    return gpu_state_nvidia() or gpu_state_amd()


class ClockSampler:
    """Samples clocks.sm in a thread while a benchmark runs - the boost-state instrument."""

    def __init__(self, every=1.0):
        self.every, self.samples, self._stop = every, [], threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            st = gpu_state()
            if st:
                self.samples.append((st["sm"], st["temp"]))
            self._stop.wait(self.every)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join(timeout=5)

    def sustained(self):
        """Median SM MHz over loaded samples (>1000 MHz); None below 3 samples.

        The minimum matters: a short benchmark gives the sampler only the model-LOAD phase,
        where clocks sit mid-ramp - measured on the reference box as a false STUCK-BOOST verdict
        (1506 read during load; the very next real benchmarks sustained 1873-1898). One or two
        samples are a coin flip, not a diagnosis.
        """
        loaded = sorted(s for s, _ in self.samples if s > 1000)
        return loaded[len(loaded) // 2] if len(loaded) >= 3 else None


def boost_verdict(sustained, sm_max, temp):
    """The #60/#61 diagnostic as a one-line verdict."""
    if sustained is None or not sm_max:
        return None
    frac = sustained / sm_max
    if frac >= 0.87:
        return f"healthy: sustained {sustained} of {sm_max} MHz max [measured]"
    hot = temp is not None and temp >= 80
    if hot:
        return (
            f"THROTTLED: sustained {sustained} of {sm_max} MHz at {temp} C - thermal; check cooling"
        )
    return (
        f"STUCK BOOST STATE: sustained {sustained} of {sm_max} MHz at cool temps - the "
        "failure mode measured in preregistrations #60/#61 (-25-30%% real speed). Consumer "
        "cards cannot reset it live: REBOOT, then re-run calibrate"
    )


def _bench_anchor(model_path, ngl, metric_tokens, llama_dir=None):
    """One llama-bench arm on the user's own file, clocks sampled. Returns (dict, err)."""
    from .runtime import find_llama

    try:
        binp = find_llama(llama_dir, "llama-bench")
    except SystemExit:
        return None, "llama-bench not found - anchor skipped (pass --llama-dir)"
    tag = f"tg{metric_tokens}"
    cmd = [binp, "-m", model_path, "-ngl", str(ngl), "-n", str(metric_tokens), "-p", "0", "-r", "1"]
    with ClockSampler() as clk:
        try:
            p = subprocess.run(
                cmd, capture_output=True, text=True, errors="replace", check=False, timeout=1800
            )
        except Exception as e:
            return None, f"llama-bench could not run ({type(e).__name__}) - anchor skipped"
    # A run that did not complete is not a measurement. llama-bench prints its row as each test
    # finishes, so a crash afterwards can leave a parseable number behind - and an anchor is
    # stored in calibration.json and rescales EVERY later prediction on this box. bench() closed
    # the same hole for its own output (PR #18); the anchor was reading through _run, which
    # discards the exit code.
    if p.returncode != 0:
        tail = " | ".join(ln.strip() for ln in (p.stdout + p.stderr).strip().splitlines()[-3:])
        return None, f"llama-bench failed (exit {p.returncode}) - anchor not recorded: {tail[:200]}"
    out = p.stdout
    for line in out.splitlines():
        if tag in line and "|" in line:
            try:
                toks = float(line.split("|")[-2].strip().split()[0])
                anchor = {
                    "placement": ("pure CPU (-ngl 0)" if ngl == 0 else "all-in-VRAM (-ngl 99)"),
                    "metric": tag,
                    "tok_s": toks,
                    "model": os.path.basename(model_path),
                    "model_gb": round(_gguf_size(model_path) / 1e9, 3),
                    "sustained_sm": clk.sustained(),
                }
                # the anchor's own spec, so plan can price this arm with the SAME formula it uses
                # for every row (active bytes with the 1.08 overhead), and rescale the ratio by
                # format (L-16) when the target's format mix differs from the anchor's
                try:
                    from . import spec as specmod

                    s = specmod.from_gguf(model_path)
                    anchor["act_gb"] = round(s["a"] * s["bits"] / 8 * 1.08, 4)
                    anchor["fmt_bw"] = s.get("fmt_bw")
                except Exception:
                    pass
                return anchor, None
            except (ValueError, IndexError):
                break
    return None, "could not parse llama-bench output - anchor skipped"


def cpu_anchor(model_path, llama_dir=None):
    """Pure-CPU tg32 on the user's own file: a real measured reference point.

    Placement chosen because it needs no VRAM-fit logic and no MoE byte accounting - it is the
    one arm that runs identically on every machine that can load the file at all.
    """
    return _bench_anchor(model_path, 0, 32, llama_dir)


def gpu_anchor(model_path, vram_gb, llama_dir=None):
    """All-in-VRAM tg128 on the user's own file - the GPU-tier anchor. Only offered when the file
    clearly fits (80% of detected VRAM), because an OOM teaches nothing and wastes minutes.
    tg128 rather than tg64: the run must outlast the model-load phase by enough for the clock
    sampler to collect real loaded samples (see ClockSampler.sustained)."""
    gb = _gguf_size(model_path) / 1e9
    if not vram_gb or gb > 0.8 * vram_gb:
        return (
            None,
            f"model {gb:.1f} GB does not clearly fit {vram_gb or 0:.0f} GB VRAM - GPU anchor skipped",
        )
    return _bench_anchor(model_path, 99, 128, llama_dir)


def cal_id(cal):
    """A short, stable fingerprint of the MEASURED machine state (C-14).

    Two calibrations of the same idle box hours apart measured RAM 23.21 -> 21.66 GB/s, the CPU
    anchor 6.72 -> 6.24 tok/s and the GPU ratio 0.75 -> 1.03. Predictions from one state scored
    against measurements from the other moved every arm of the model ladder by 5-12 points -
    more than most of the effects being tested. A predicted-vs-measured number is only meaningful
    when both sides come from the same state, so every state gets a name and every measurement
    records which one it was taken under.
    """
    import hashlib

    if not cal:
        return None
    parts = [f"{cal.get('ram_bw_measured')}", f"{cal.get('disk_bw_measured')}"]
    for a in cal.get("anchors") or []:
        parts.append(f"{a.get('placement')}:{a.get('tok_s')}:{a.get('sustained_sm')}")
    return hashlib.sha1("|".join(parts).encode(), usedforsecurity=False).hexdigest()[
        :8
    ]  # fingerprint, not auth


def drift_vs(prev, cur, tol=0.03):
    """[(field, old, new, pct)] for measured values that moved more than tol between states."""
    out = []

    def cmp(name, a, b):
        if a and b and abs(b - a) / a > tol:
            out.append((name, a, b, (b - a) / a * 100))

    cmp("ram_bw", prev.get("ram_bw_measured"), cur.get("ram_bw_measured"))
    cmp("disk_bw", prev.get("disk_bw_measured"), cur.get("disk_bw_measured"))
    pa = {a.get("placement"): a for a in (prev.get("anchors") or [])}
    for a in cur.get("anchors") or []:
        p = pa.get(a.get("placement"))
        if p:
            cmp(f"anchor {a.get('placement')}", p.get("tok_s"), a.get("tok_s"))
    return out


def load():
    """Return (calibration dict, age_days) or (None, None). Used by plan."""
    try:
        with open(CAL_PATH, encoding="utf-8") as f:
            cal = json.load(f)
        age = (time.time() - cal.get("ts", 0)) / 86400
        return cal, age
    except (OSError, ValueError):
        return None, None


def run(a):
    print("quantprobe calibrate - measuring THIS machine (nothing is sent anywhere)\n")
    cal = {
        "ts": time.time(),
        "date": time.strftime("%Y-%m-%d"),
        "host": platform.node(),
        "tool_version": __import__("quantprobe").__version__,
    }

    ram_bw, why = measure_ram_stream()
    if ram_bw:
        cal["ram_bw_measured"] = ram_bw
        print(
            f"  RAM stream: {ram_bw:.2f} GB/s [measured] - this replaces the spec-sheet "
            "number, which overstates what decode gets"
        )
    else:
        print(f"  RAM stream: {why}")

    st = gpu_state()
    if st:
        cal["gpu"] = st
        print(
            f"  GPU: {st['name']}, idle {st['sm']} MHz (max {st['sm_max'] or '?'}, {st['temp']} C) [os]"
        )
    else:
        print("  GPU: none detected (nvidia-smi absent/empty)")

    model = getattr(a, "model", None)
    if model and os.path.isfile(model):
        from .detect import measure_disk

        bw, info = measure_disk(model, detail=True)
        cal["disk_bw_measured"] = round(bw, 2)
        cal["disk_probe"] = info
        print(f"  disk: {cal['disk_bw_measured']:.2f} GB/s sequential on your file [measured]")
        # prereg #97: no longer one sample, and no longer your job to spot the warm one. The
        # minimum over disjoint regions is the estimate, because nothing reads faster than the
        # device except cache. Measured: 6 of 8 single draws on a 73%-warm file returned
        # >1.5 GB/s (max 2.854, a 6.3x error) while the minimum stayed correct.
        print(f"        (minimum of {info['samples']} probes at random offsets: {info['draws']})")
        if info["warm_draws"]:
            print(
                f"        {info['warm_draws']} of {info['samples']} draws came back >2x the "
                f"minimum - those regions were served from page cache,\n         not disk. The "
                f"minimum above is used and is the right number; this line is only telling you "
                f"why\n         the draws disagree. A single-sample probe could have shipped "
                f"one of the fast ones. (C-17/#97)"
            )
        if not getattr(a, "skip_bench", False):
            cal["anchors"] = []
            print(
                "  anchor: running llama-bench -ngl 0 tg32 on your file (1-10 min on big models)..."
            )
            anchor, why = cpu_anchor(model, getattr(a, "llama_dir", None))
            if anchor:
                cal["anchors"].append(anchor)
                print(
                    f"  anchor: {anchor['tok_s']:.2f} tok/s pure-CPU on "
                    f"{anchor['model']} ({anchor['model_gb']:g} GB) [measured]"
                )
            else:
                print(f"  anchor: {why}")
            vram_gb = None
            if st:
                # Try nvidia-smi first, fall back to rocm-smi for AMD
                out = _run(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.total",
                        "--format=csv,noheader,nounits",
                    ]
                )
                if out.strip():
                    try:
                        vram_gb = float(out.strip().splitlines()[0]) / 1024
                    except (ValueError, IndexError):
                        pass
                if not vram_gb:
                    from .detect import _rocm_state

                    rc = _rocm_state()
                    if rc and rc[0].get("vram_gb"):
                        vram_gb = rc[0]["vram_gb"]
            ganchor, gwhy = gpu_anchor(model, vram_gb, getattr(a, "llama_dir", None))
            if ganchor:
                cal["anchors"].append(ganchor)
                print(
                    f"  anchor: {ganchor['tok_s']:.2f} tok/s all-in-VRAM on "
                    f"{ganchor['model']} [measured]"
                )
                v = boost_verdict(
                    ganchor.get("sustained_sm"),
                    st and st.get("sm_max"),
                    st and st.get("temp"),
                )
                if v:
                    cal["boost_verdict"] = v
                    print(f"  GPU under load: {v}")
            else:
                print(f"  anchor: {gwhy}")
    elif model:
        print(f"  --model: file not found: {model}")
    else:
        print("  (pass --model your.gguf to also measure disk + a real decode anchor)")

    # C-14: name this machine state, and say out loud how far it drifted from the last one.
    # Silent drift is what made a day of predicted-vs-measured numbers partly fiction.
    prev, _ = load()
    cal["cal_id"] = cal_id(cal)
    if prev:
        moved = drift_vs(prev, cal)
        if moved:
            print(
                f"\n  DRIFT since the last calibration ({prev.get('date')}, "
                f"id {prev.get('cal_id', '?')}):"
            )
            for name, old, new, pct in moved:
                print(f"    {name}: {old} -> {new}  ({pct:+.1f}%)")
            print(
                "    Measurements taken under the OLD state cannot be scored against "
                "predictions from this one - that comparison moved every arm of our own model "
                "ladder by 5-12 points, more than most real effects (C-14). Re-measure, or "
                "compare only within one state."
            )
        else:
            print(f"\n  no drift since {prev.get('date')} (same machine state)")
    os.makedirs(CAL_DIR, exist_ok=True)
    with open(CAL_PATH, "w", encoding="utf-8") as f:
        json.dump(cal, f, indent=1)
    print(f"\n  saved: {CAL_PATH}  [state id {cal['cal_id']}]")
    print("  plan/optimize/auto now use the measured values automatically (tagged [calibrated]).")
    print("  Delete the file to return to auto-detection. Re-run after RAM/driver changes.")
    return cal
