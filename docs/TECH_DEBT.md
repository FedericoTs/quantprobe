# Technical debt register

**Audit of 2026-11-28.** It covered the `quantprobe/` package (10,250 lines in 18 modules), its
tests (`tests/smoke.py` plus 14 files), CI and tooling, and the repository layout. The research
scripts under `weights/` and the pre-registrations were out of scope for changes: they are
evidence, and editing them would change the record.

**How it was done.** Four read-only audits ran in parallel: the planner, the core and CLI
modules, the runtime and platform layer, and the tests and tooling.

- **Bug claims.** Every bug they reported was reproduced, or confirmed by reading the code, before
  anything changed. One was dropped as mis-described.
- **Fixes.** Each fix shipped with a regression test, and that test was run against the old code
  to show it fails there.
- **Refactors.** Each refactor had to reproduce **438 deterministic CLI outputs byte for byte**.
  They cover plan over 10 models × 17 machines with `--ctx` and `--bits` variants, optimize,
  target, `run`/`bench --dry`, `quantize --dry`, report on four real GGUFs, and every `--help`.
  Refactors also had to pass the full suite.

**Priority** = (impact + risk) × (6 − effort), each scored 1–5. Higher means do it sooner.

## Done in this pass

### Bugs fixed (behaviour changes, each with a test that fails on the old code)

| | Defect | Commit |
|---|---|---|
| 1 | `report --gguf FILE` crashed with `AttributeError` on every calibrated machine. That is the documented use, and CI never calibrates. | de02ca6 |
| 2 | `run`, `bench`, `dashboard`, `optimize`, `target` and `auto` crashed on `--vram` without `--vram-bw`. Each had its own copy of hardware resolution without `plan`'s guard. There is now one guard, `plan.vram_bw_or_borrow`. | 438c48f |
| 3 | `probe --apply --imatrix auto`, and so every `auto --custom` build, calibrated the importance matrix on the **evaluation text**. That inflates any perplexity measured on it afterwards. It now uses WikiText-2 train. | 54aa1f6 |
| 4 | `audit-ollama` searched for `llama-bench` by walking up to the drive root: a planted-binary risk on a pip install. It also ignored `--llama-dir`. | 9cbfc84 |
| 5 | A hybrid MoE winner printed no speculation advice in `plan`, while `report` printed the measured advice for the same input. The marker was read from the row name instead of its flags. | f90d8a1 |
| 6 | HEDT and server CPUs were priced as dual-channel, 2–4× under their RAM bandwidth, because `platform.processor()` is not the brand name. | 53858dc |
| 7 | "RTX A1000" was priced as an A100, about 10× too fast, because table lookup used plain substring matching. | 18e2139 |
| 8 | A crashed `llama-bench` anchor was stored in `calibration.json`, and a failed `llama-quantize` build reported success. | 26e5047 |
| 9 | `optimize` treated atlas keys as a generic 13B model, and crashed with `IndexError` when `--max-quality` excluded everything. `auto` shares the same code. | 2a87517 |

### Tooling fixed

| Change | Commit |
|---|---|
| The smoke runner's three gaps are closed: a `SystemExit` from code under test no longer ends the run, a failure now names its line, and **16 silent passes** (missing resource reported as `ok`) now report as skips. Single tests can be run with `python tests/smoke.py <name>`. | 63886c6 |
| `verify.py` ran only audit checks A and B, and now also runs C and D. Its lock check was relative to the working directory. `findings.py` never validated `E-` ids. | 6d561c1 |
| The sdist no longer ships the four legacy `evocompress` tests. A broken, unreferenced `run_tokps.cmd` was removed. | 82e8f16 |

### Refactors (output byte-identical)

| Change | Commit |
|---|---|
| Verified dead code removed: the unread `gl` default and `geta_w` alias in `evaluate`, the always-true mmap branch, a `probe.sh` arm that could never run, and a duplicated regex helper | c3887e6 |
| One llama.cpp locator, `quantprobe/llamacpp.py`, replacing three drifting copies | ca9e24c |
| `cli.main` (446 lines) split into one parser builder per command plus a dispatch table | 0d5deaa |
| `plan.run` (390 lines, complexity 35) split into ten section printers | 9c63fc1 |

| Measure | Before | After |
|---|---|---|
| Functions above cyclomatic complexity 20 | 5 | 3 |
| Functions over 200 lines | 4 | 2 |
| Functions over 100 lines | 16 | 14 |
| Smoke tests | 211 | 221 |
| Tests that pass silently when they cannot run | 16 | 0 |

## Open debt, by priority

### Correctness: behaviour changes, so each needs its own test and a re-check of the measurement it quotes

| ID | Item | I | R | E | P |
|---|---|---|---|---|---|
| O2 | `target` never auto-detects or calibrates, and prints a run command with `--machine custom` and model keys that `check_presets` rejects. It overwrites `qwen3-235b` from `plan`, so KV is underpriced about 2× with `--ctx`; `llama3-70b` duplicates `llama-70b`. Fix together with A2. | 4 | 4 | 3 | 24 |
| O3 | `optimize`'s KV-q8 row prints a launch line without `-ctk/-ctv q8_0`, and prices q8 KV at ×0.75 where `plan` uses 8.5/16. | 3 | 3 | 2 | 24 |
| O7 | `calibrate` problems:<br>• `gpu_state_amd` can pass `sm=None`, so a `TypeError` escapes after the benchmark.<br>• The calibration write is not atomic.<br>• `CAL_PATH` is fixed at import, so tests read the real `~/.quantprobe`. | 3 | 3 | 2 | 24 |
| O9 | `dashboard` problems:<br>• `--dry` still launches llama-server.<br>• It plans for `--ctx` but launches without `-c`.<br>• Its readiness loop gives up silently after about 100 minutes. | 3 | 3 | 2 | 24 |
| O1 | **The release gate is red.** Audit check A reports five scored pre-registrations (2026-08-09 to 2026-08-16) with no `Wired into:` line, so `verify.py` layer 5 fails. Each needs its verdict read and its landing point recorded. | 2 | 4 | 2 | 24 |
| O6 | The I-quant warning uses `codebook_share or iq_share`, so a genuine `0.0` falls back to the IQ share and prices a re-download gain `evaluate` does not model. | 2 | 2 | 1 | 20 |
| O8 | `audit-ollama` `unload` problems:<br>• A fixed 4,500 MiB threshold means a card of 4 GB or less is never "free".<br>• A missing reading counts as 0.<br>• Only GPU 0 is checked. | 2 | 3 | 2 | 20 |
| O12 | `bench`'s `±` parser depends on the console code page (fails on cp932, for example). | 2 | 2 | 1 | 20 |
| O5 | The plan prints advice that contradicts itself:<br>• `phase_advice` quotes a ub-2048 prefill measurement for a split now capped at ub 1024.<br>• The concurrency footer contradicts `serving_advisory`'s measured 219 tok/s on all-in-VRAM rows.<br>• The dense headline (5.8×) is not the number the over-sell check bounds (2.10×).<br>• "4.7x" sits next to its own 4.63× pair.<br>• Text says "capped at 2048".<br>• The expert-cache row keeps a retired 1.2 GB reserve. | 3 | 3 | 3 | 18 |
| O10 | Laptop GPUs are priced as desktop parts, and unknown AMD cards get the NVIDIA default. | 3 | 3 | 3 | 18 |
| O4 | `--any-runtime` does nothing. | 2 | 2 | 2 | 16 |
| O11 | In `run` chat, Ctrl-C (llama-cli's interrupt key) kills llama-cli. Medium confidence. | 2 | 2 | 2 | 16 |
| O13 | Small defects:<br>• The `auto` wizard crashes on a non-numeric tok/s.<br>• `quantize --protect 36` crashes.<br>• A wrong `--llama-dir` falls back to PATH silently.<br>• `auto` runs `detect()` twice.<br>• `fetch deepseek-16b` gets Base while `auto` gets Instruct.<br>• The 100 MB filter runs before split parts are grouped. | 2 | 2 | 2 | 16 |

### Security and hardening

| ID | Item | I | R | E | P |
|---|---|---|---|---|---|
| S3 | Ollama manifest digests are not validated, so a `sha256-../..` path escapes the blobs folder. A model name starting with `-` reaches `ollama run`'s arguments. | 2 | 3 | 1 | 25 |
| S1 | `dashboard`: llama-server's CORS `*` with no API key lets any web page read `127.0.0.1:<port>`. The proxy has no Host check (DNS rebinding) and accepts `text/plain` POSTs (CSRF). `{{MODEL}}` is inserted into the HTML unescaped. A per-launch `--api-key` changes the printed command, so it needs approval. | 3 | 4 | 3 | 21 |
| S2 | On Windows, `shutil.which` and bare `powershell`/`nvidia-smi`/`rocm-smi` search the current directory first. | 2 | 3 | 2 | 20 |
| S4 | bandit runs at medium severity, so its subprocess checks (B603/B607) never report. | 1 | 2 | 1 | 15 |

### Architecture and code (pure refactors, verified by the golden harness)

| ID | Item | I | R | E | P |
|---|---|---|---|---|---|
| A2 | Four model catalogs (`plan.MODELS`, `auto`, `target`, `fetch`) should become one data-only `presets.py`. `target`'s divergent values are O2. | 4 | 4 | 2 | 32 |
| A4 | Running llama.cpp: the locator is now shared (`llamacpp.py`), but exit-code policy, timeouts and output parsing are still per call site. There are four llama-bench row parsers, and `calibrate._run` swallows errors. Next: `capture()`, `bench_argv()` and `parse_bench()` in `llamacpp.py`. | 4 | 4 | 2 | 32 |
| A3 | Hardware resolution still lives in four places. The VRAM guard is now shared; route `runtime.best_flags`, `optimize.resolve` and `target.hw_of` through `resolve_hw`. | 5 | 5 | 3 | 30 |
| A5 | Magic numbers in `plan.py` should become named constants:<br>• 0.90 usable VRAM, 14 sites<br>• ×1.08 overhead, 8 or more sites<br>• 0.95 disk, 0.85/0.45, `n_layer or 32`, 192.2, 0.544<br>• `0.62`, which is `ETA_R_DENSE` typed again: drift<br><br>Equal literals with different meanings must stay distinct. | 3 | 4 | 2 | 28 |
| A1 | `plan.evaluate` is 377 lines with 18 parameters and 8 row blocks; each row's tok/s is spelled out again next to its terms. Split into one builder per row. Floating-point addition order and stable-sort ties are load-bearing, and `docs/index.html` re-implements it in JS, parity-tested by row name. | 5 | 4 | 3 | 27 |
| A6 | Placement kinds are encoded as row-name substrings, with at least six marker sets. Make them named predicates, then a `Row.kind` field. | 4 | 4 | 3 | 24 |
| A9 | Import cycles hidden by function-local imports (probe→auto, fetch→auto), and two HTTP stacks (requests and urllib). Move Hugging Face and WikiText access into `fetch.py`. | 3 | 3 | 2 | 24 |
| A10 | Stale comments: "SPLIT is excluded", "reserve applies ONLY to the MoE split", "ceil" over a floor, "within 4x" over a 2× check, and more. | 2 | 2 | 1 | 20 |
| A7 | Long functions: `auto.run` 290, `spec.from_gguf` 200, `report._limits` 200, `fetch.fetch` 192, `probe.run` 184, `optimize.run` 134, `calibrate.run` 134, `detect` 130. | 3 | 2 | 3 | 15 |
| A8 | Hidden state:<br>• Private `hw` keys (`_cal_active`, `_gpu_ratio`, …).<br>• `args` used as the interface: `spec.apply` writes about 13 attributes, including a private `_spec`.<br>• 8-tuples returned.<br><br>Make them dataclasses, or NamedTuples that still unpack. | 3 | 3 | 4 | 12 |

### Tests

| ID | Item | I | R | E | P |
|---|---|---|---|---|---|
| T2 | Commit the golden-output harness. It needs the CPU count pinned, because printed `--threads` depends on the machine. | 4 | 4 | 2 | 32 |
| T1 | `smoke.py` is 5,456 lines with a custom runner, 16 `sys.path` inserts (one adds `quantprobe/` itself) and order dependence. First a pytest adapter: a `tests/conftest.py` collection hook with zero test edits. Then split by area. 22 tests that pre-registrations cite stay in `smoke.py`. | 4 | 3 | 2 | 28 |
| T3 | Machine dependence: fixed temp file names, a directory walk into `.claude/worktrees`, hard-coded `D:/` paths, and reads of the real `~/.quantprobe`. | 2 | 3 | 1 | 25 |
| T4 | About 10 live Hugging Face tests mixed into the unit run. `cli()` has no timeout, and the CI job has no `timeout-minutes`. | 3 | 3 | 2 | 24 |
| T5 | 23 smoke tests import `weights/` research scripts. A commit that only added a pre-registration once turned product CI red. Give them a research marker and their own job. | 3 | 2 | 2 | 20 |
| T6 | `tests/` and the top-level scripts are never linted. | 2 | 2 | 2 | 16 |
| T7 | Seven `run_smoke` hooks in five styles. | 2 | 2 | 3 | 12 |

### Tooling and infrastructure

| ID | Item | I | R | E | P |
|---|---|---|---|---|---|
| I1 | CI never tests the built wheel; `smoke` runs the repository source. Add build, `twine check`, and install-from-wheel in a clean venv. | 4 | 4 | 2 | 32 |
| I2 | The e2e job pins llama.cpp b10098, older than the flag changes that broke `run` and `bench`. Python 3.13 and 3.14 are claimed but never tested. | 4 | 4 | 2 | 32 |
| I4 | Nothing enforces formatting before a push: this pass pushed two unformatted files and CI caught them. pre-commit pins Python 3.11, which isn't on the dev box. | 2 | 3 | 1 | 25 |
| I3 | Releases are manual (tag plus twine from a checkout), so a stale `dist/` is possible. Use a tag-triggered workflow with Trusted Publishing. | 3 | 4 | 3 | 21 |

### Documentation

| ID | Item | I | R | E | P |
|---|---|---|---|---|---|
| D1 | `docs/index.html` and `docs/simulator.html` are byte-identical copies kept in sync by hand, and only one is checked. | 3 | 3 | 1 | 30 |
| D2 | Three backlogs: `FUTURE.md`, `docs/ROADMAP.md`, `docs/PRODUCT_GAPS.md`.<br>• README and QUICKSTART repeat the quickstart.<br>• Several pages cite v1.21 or older.<br>• The GitHub Pages folder holds social-media drafts and `NOTES_*`. | 2 | 1 | 2 | 12 |
| D3 | `plan --machine` help lists 5 of the 17 presets. (The `__init__` docstring's "Three commands" was fixed in v1.40.0; there are 15.) | 1 | 1 | 1 | 10 |

### Owner decisions (not technical calls)

- **The legacy packages.** `evocompress/`, `cmcore/` and `experiments/`, and the `Makefile`, `requirements.txt` and root `conftest.py` that serve them. Nothing in quantprobe, CI or packaging uses them, but some `weights/` scripts import them, so tag an archive first. `data/`, `results/` and `demo/` go with them; `demo/` uses removed flags and machine paths.
- Moving the drafts out of the GitHub Pages folder.
- Trusted Publishing for releases.
- Making pytest the gate. CONTRIBUTING currently promises that `smoke.py` needs no pytest.
- A per-launch API key for `dashboard`, which changes the printed command.

## Remediation plan

| Phase | Effort | Items |
|---|---|---|
| 1, **done** | this pass | 9 bug fixes, the tooling fixes, 4 refactors |
| 2, next | about a day, alongside feature work | T2 (commit the harness), D1, S3, O6, O12, A10, T3, I4, O1 |
| 3 | 2–3 days | A2 with O2, A3, A4 with O7 and O9, A5, T1, I1, I2 |
| 4 | about a week | A1 (evaluate, with floating-point order discipline), A6, A8, O5 (each claim re-checked against its measurement), S1, I3 |
| 5 | | Owner decisions |

**Rule for every item.** A behaviour change ships with a test that fails on the old code. A
refactor must reproduce the golden outputs byte for byte. Each lands in its own commit, so a
golden diff can always be attributed.
