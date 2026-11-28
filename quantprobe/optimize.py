"""quantprobe optimize - the cheapest path to a target speed.

A pure SEARCH LAYER over the frozen decode law: enumerate lever combinations, price each with
plan.evaluate(), rank by (meets target, quality cost, euros, speed). The law is never modified -
the optimizer only reads it, so every published anchor is untouchable by construction.

Levers and their measured gates:
  bits      effective bits/weight ladder, priced with the DEPTH-AWARE quality curve (measured;
            uniform quantization costs ~1.3x more quality at <=2.5 bits - Gemma 1.91x vs 1.45x)
  kv-q8     quantized K-cache (kvp x0.75). GATED OFF on weak-decode GPUs: measured -83%
            at 16k depth on Pascal (2026-07-24, no flash attention -> per-token dequant tax).
            Offered [est] only where geta >= 0.5; verify with `bench --depth`.
  prune     REAP-class 50% expert pruning (total x0.82, file shrinks, active bytes UNCHANGED).
            Measured +39% out-of-domain perplexity (pre-registration #8) - domain-specialized,
            never ranked first without --allow-prune.
  hardware  upgrade deltas from the projections table: XMP (free), +16GB RAM, NVMe. Ranked by
            relative cost internally; no currency figures are shown (region- and time-dependent).
"""

from __future__ import annotations

from . import plan as planmod

BITS_LADDER = [2.0, 2.5, 3.0, 3.5, 4.5]
REALIZE = {
    2.0: "quantize --gguf <f16> --protect-late 8   (base Q2_K, narrow probed band)",
    2.5: "quantize --gguf <f16> --protect-late 12  (base Q2_K - the validated default)",
    3.0: "quantize --gguf <f16> --protect-late 20  (or base Q3_K_S)",
    3.5: "fetch a Q3_K_M and probe --apply",
    4.5: "fetch a Q4_K_M (straight; no probe needed at 4-bit)",
}
HW_DELTAS = [
    ("as-is", 0, {}),
    ("+16GB RAM (used)", 40, {"rc": +16}),
    ("NVMe SSD", 100, {"db_min": 3.5}),
    ("+RAM & NVMe", 140, {"rc": +16, "db_min": 3.5}),
]


def resolve(a):
    planmod.check_presets(a)
    """Model + machine resolution, same semantics as plan.run (autospec + autodetect included)."""
    from . import spec as specmod

    specmod.apply(a, quiet=True)
    if getattr(a, "bits", None) is None:
        a.bits = 2.5
    # Same lookup as plan.build_rows: a preset, else an atlas recipe key. optimize skipped the
    # recipe step, so `optimize --model qwen3.8-27b` (which plan resolves to the measured
    # Qwen3.8-27B) silently optimized a generic 13B "custom model".
    mdl = getattr(a, "model", None)
    m = (
        dict(planmod.MODELS[mdl])
        if mdl in planmod.MODELS
        else (planmod.recipe_model(mdl) or {} if mdl else {})
    )
    t = a.total or m.get("t") or 13.0
    ac = a.active or m.get("a") or t
    ne = a.always_active or m.get("ne") or (ac if ac >= t * 0.9 else ac * 0.35)
    moe = m.get("moe", ac < t * 0.9)
    hw = (
        dict(planmod.MACHINES[a.machine]) if getattr(a, "machine", None) in planmod.MACHINES else {}
    )
    if not hw and all(
        getattr(a, k, None) is None for k in ("vram", "vram_bw", "ram", "ram_bw", "disk_bw")
    ):
        from . import detect as detmod

        auto, _ = detmod.detect()
        hw = {
            "vc": auto["vram"],
            "vb": auto["vram_bw"],
            "rc": auto["ram"],
            "rb": auto["ram_bw"],
            "db": auto["disk_bw"],
            "geta": auto.get("geta", 0.45),
            "gl": auto.get("gl"),
            "hint": "THIS machine [auto-detected]",
        }
        print("[quantprobe] hardware auto-detected (pass --machine/flags to optimize another box)")
        # the SAME calibration path plan/bench use - without it optimize searched over
        # uncalibrated constants and disagreed with plan about the same machine (the v1.10.5
        # cross-command bug class; found by audit before any user hit it)
        planmod.apply_calibration_overrides(hw, a)
    vc = planmod.agg_cap(a.vram) if a.vram is not None else hw.get("vc", 0)
    vb = planmod.agg_bw(a.vram_bw, 0.85) if a.vram_bw is not None else hw.get("vb", 0)
    vb = planmod.vram_bw_or_borrow(vc, vb)
    rc = a.ram if a.ram is not None else hw.get("rc", 16)
    rb = a.ram_bw if a.ram_bw is not None else hw.get("rb", 40)
    db = planmod.agg_bw(a.disk_bw, 0.75) if a.disk_bw is not None else hw.get("db", 0.5)
    geta = hw.get("geta", 0.45)
    gl = hw.get("gl")
    # size-classed anchor dispatch, same function as plan/bench. Bits are being SEARCHED here,
    # so the size class is evaluated at a representative 4.5 bits - the class boundary is a 4x
    # band, which no bits choice inside the search range crosses for a given model.
    vb, geta = planmod.resolve_gpu_eta(hw, a, ac, getattr(a, "bits", None) or 4.5, vb or 0, geta)
    rb = planmod.resolve_cpu_bw(hw, a, ac, getattr(a, "bits", None) or 4.5, rb or 40)
    ctx = getattr(a, "ctx", 0) or 0
    kvp = (
        a.kv_per_pos * 1024 if getattr(a, "kv_per_pos", None) else m.get("kvp", planmod.DEFAULT_KVP)
    )
    return (
        m,
        t,
        ac,
        ne,
        moe,
        (vc or 0, vb or 0, rc or 16, rb or 40, db or 0.5, geta, gl),
        ctx,
        kvp,
    )


def run(a):
    m, t, ac, ne, moe, (vc, vb, rc, rb, db, geta, gl), ctx, kvp = resolve(a)
    tgt = getattr(a, "tps", None)
    maxq = getattr(a, "max_quality", None) or 1.12
    allow_prune = getattr(a, "allow_prune", False)
    kvq_ok = geta >= 0.5  # measured gate: Pascal-class collapses (-83% @16k)
    rows = []
    q_best = min(planmod.qual_of(moe, bits) for bits in BITS_LADDER)
    if q_best > maxq:
        # Every rung of the ladder costs more quality than the ceiling allows, so nothing can be
        # ranked; this used to fall through to `ranked[0]` and crash with IndexError.
        raise SystemExit(
            f"--max-quality {maxq:g} excludes every configuration: the best this model reaches "
            f"is x{q_best:.2f} (at {max(BITS_LADDER):g} bits). Raise --max-quality to at least "
            f"{q_best:.2f}, or drop it."
        )
    for hw_name, euro, delta in HW_DELTAS:
        rc2 = rc + delta.get("rc", 0)
        db2 = max(db, delta.get("db_min", db))
        if euro and rc2 == rc and db2 == db:
            continue  # delta changes nothing on this box
        for bits in BITS_LADDER:
            for prune, pf in ((False, 1.0),) + (((True, 0.82),) if allow_prune and moe else ()):
                for kvq, kf in ((False, 1.0),) + (((True, 0.75),) if kvq_ok and ctx > 0 else ()):
                    q = planmod.qual_of(moe, bits)  # in-domain qual; OOD flagged in text
                    if q > maxq:
                        continue
                    _, _, cfgs = planmod.evaluate(
                        t * pf,
                        ac,
                        ne,
                        moe,
                        bits,
                        vc,
                        vb,
                        rc2,
                        rb,
                        db2,
                        geta,
                        1.0,
                        gl,
                        ctx=ctx,
                        kvp=kvp * kf,
                        n_layer=planmod.effective_n_layer(a, m),
                    )
                    if not cfgs:
                        continue
                    if not getattr(a, "any_runtime", False):
                        cfgs = [c for c in cfgs if "expert cache" not in c[0]] or cfgs
                    name, tps, warn, flags = cfgs[0]
                    desc = f"{bits:g}-bit depth-aware + {name}"
                    tags = []
                    if prune:
                        tags.append("PRUNED: +39% out-of-domain ppl measured - domain use only")
                    if kvq:
                        tags.append("KV q8 [est - needs FA; measured trap on Pascal-class]")
                    if hw_name != "as-is":
                        desc += f" + {hw_name}"
                    rows.append(
                        {
                            "tps": tps,
                            "q": q,
                            "euro": euro,
                            "bits": bits,
                            "desc": desc,
                            "tags": tags,
                            "flags": flags,
                            "warn": warn,
                        }
                    )
    # Pareto: drop rows beaten on every axis
    keep = []
    for r in sorted(rows, key=lambda x: (-x["tps"], x["q"], x["euro"])):
        if not any(
            k["tps"] >= r["tps"]
            and k["q"] <= r["q"]
            and k["euro"] <= r["euro"]
            and (k["tps"], k["q"], k["euro"]) != (r["tps"], r["q"], r["euro"])
            for k in keep
        ):
            keep.append(r)
    if tgt:
        meeting = [r for r in keep if r["tps"] >= tgt]
        ranked = (
            sorted(meeting, key=lambda x: (x["q"], x["euro"], -x["tps"]))
            or sorted(keep, key=lambda x: -x["tps"])[:1]
        )
        headline = (
            "cheapest configuration meeting the target"
            if meeting
            else "TARGET NOT REACHABLE on this hardware - fastest available:"
        )
    else:
        ranked = sorted(keep, key=lambda x: (-x["tps"], x["q"], x["euro"]))
        headline = f"speed frontier (quality ceiling x{maxq:.2f})"
    print(
        f"\nquantprobe optimize - {m.get('hint', 'custom model')} on "
        f"{'this machine' if not getattr(a, 'machine', None) else a.machine}"
        + (f" | target {tgt:g} tok/s" if tgt else "")
        + (f" | ctx {ctx}" if ctx else "")
    )
    print(f"  {headline}\n")
    for i, r in enumerate(ranked[:6]):
        star = "*" if i == 0 else " "
        euro = "free" if r["euro"] == 0 else "hw upgrade"
        print(f"  {star} {r['tps']:6.1f} tok/s  quality x{r['q']:.2f}  {euro:>7s}  {r['desc']}")
        for tag in r["tags"]:
            print(f"                [{tag}]")
    best = ranked[0]
    # This ranking is at its most misleading exactly here. It orders by a bandwidth model, so when
    # everything fits in VRAM it puts 2-bit above 4.5-bit (305 vs 197 tok/s on a 24 GB card).
    # Measured, that gap does not exist: same 7B, all in VRAM, Q2_K vs Q4_K_M is 36% smaller and
    # 4% SLOWER (pre-registration #16). `plan` already says so; `optimize` is the command that
    # actually does the ranking, so it has to say so too - a warning only one of two commands
    # gives is the inconsistency class that cost us the plan-vs-bench correction.
    roomier = next((r for r in ranked if r["bits"] >= 4.5 and "all in VRAM" in r["desc"]), None)
    if "all in VRAM" in best["desc"]:
        print("\n  note: we do not have a point prediction for all-in-VRAM - measured efficiency")
        print("  varies too much across models for the number above to carry a band. What we can")
        print("  state is one-sided and exception-free: in 13 of 13 benchmarks real speed was")
        print("  >= 0.90x this number, and in 12 of 13 it was HIGHER, typically 1.1x-1.8x. Read it")
        print("  as a floor, not a ceiling.")
        if roomier and best["bits"] < 4.5:
            print(
                "  It also already fits, and a lower quant buys almost nothing once it does: the same"
            )
            print("  7B at Q2_K vs Q4_K_M is 36% smaller and 4% SLOWER. The honest pick here is")
            print(
                f"  {roomier['bits']:g}-bit (quality x{roomier['q']:.2f}) - same speed in practice, better answers."
            )
        print(
            "  We only have one GPU, and one GPU cannot fix this. `quantprobe bench --contribute`"
        )
        print(
            "  turns your machine into the datapoint that would - you review it before sending, and"
        )
        print("  results OUTSIDE our predicted band are the most valuable ones we can receive.")
    print("\n  realize the pick:")
    print(f"    quantprobe {REALIZE.get(best['bits'], 'quantize')}")
    print(f"    quantprobe run --gguf <the file> ...   # launches with: {best['flags']}")
    print("\n  (search over the validated law only - no new physics; quality = depth-aware recipe,")
    print("   uniform quantization costs ~1.3x more at <=2.5 bits. Estimates +/-25%.)")
    return ranked
