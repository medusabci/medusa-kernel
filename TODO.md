# TODO — medusa-kernel

What is left before 2.0 (a breaking release, no 1.x back-compatibility) can ship,
plus known follow-ups.

> Component context: [`AGENTS.md`](AGENTS.md). Global conventions: [`../AGENTS.md`](../AGENTS.md).

IDs start at K11 (K1–K10 were an earlier plan).

## Tracking table
| ID | Title | Impact | Effort | Status |
|----|-------|--------|--------|--------|
| K11 | Get CI green on `2.0` | High | Low | Done |
| K14 | Bring `AGENTS.md` up to date | Medium | Medium | Done |
| K16 | Test coverage: close the gaps, raise the CI gate | High | Medium | Pending |
| K17 | Widen the quality gates | Medium | High | Pending |
| K18 | `TRCAPipeline` for VEP spellers | Medium | Medium | Pending |
| K19 | Analysis modules for `vep_spellers` and `neurofeedback` | Medium | Medium | Pending |
| K20 | Remove `cross_cwt` | Low | Low | Done |
| K21 | Remove leftover files | Low | Low | Done |
| K22 | Release setup | High | Low | Pending (external) |
| K23 | Migrate ecosystem consumers to 2.0 | High | High | Pending |

---

## K11 — Get CI green on `2.0`

**Problem**
The `tests` workflow failed on `2.0` from 2026-06-30 to 2026-12-22. The causes
were fixed (branch triggers, Qt libraries on Linux, four stale tests), and run
`51bf41a` passed all five jobs. The docs are deployed to `gh-pages`, and GitHub
Pages serves them at https://medusabci.github.io/medusa-kernel/ (since
2026-12-22).

**Proposed solution**
Switch on Pages. (Done.)

**Required changes**
- [x] Confirm that `test` (3 OS), `lint`, `headless` and `docs-build` are green.
- [x] Enable GitHub Pages on the `gh-pages` branch (Settings → Pages; manual).
- [x] `docs.yml`: drop the "CPU-only PyTorch" steps (`uv run pip` has no pip in
  a uv venv, and the strict build does not need torch).
- [x] `tests.yml`: a newer push cancels the older run on the same branch. The
  macOS job can wait 15 min for a runner and then be cancelled ("not acquired"),
  and stale runs made that worse.

---

## K14 — Bring `AGENTS.md` up to date

**Problem**
`AGENTS.md` no longer matches the code:
- §2 has no `pipelines/` row. The pipeline architecture is described only in
  `src/medusa/pipelines/TODO.md`, a design log that is partly stale (it still
  describes the dropped MI + NFT merge).
- The sections do not follow the workspace template (`../AGENTS.md` §5.1).

**Proposed solution**
Restructure `AGENTS.md` to the template, describe the current state of
`pipelines/`, then retire `pipelines/TODO.md`.

**Required changes**
- [x] `AGENTS.md`: template sections; a `pipelines/` row in §2 and a `2.bis`
  section on the pipeline architecture.
- [x] `tests/test_headless_imports.py`: cover `medusa.pipelines` (it already
  imports without Qt or torch; the test still excluded it).
- [x] Stale references: `CommandDecoder` in `pipelines/base.py` (Layer 2 is
  `select_commands`); K9 entries in `docs/contributing.md`, `pyproject.toml`
  and `tests.yml`.
- [x] The user deletes `src/medusa/pipelines/TODO.md` (its open items are K18 and
  K19).

---

## K16 — Test coverage: close the gaps, raise the CI gate

**Problem**
Coverage is 50 % without torch (what CI measures) and 57 % with torch
(2026-12-22). The CI gate is still `--cov-fail-under=15`, so coverage could fall by
35 points without CI failing. The least covered code:
- `pipelines/bci/neurofeedback/` (26–44 %, no tests of its own) and
  `motor_decoding/decoding/mi_eegsym.py` (0 %).
- Connectivity metrics `aec` (16 %) and `iac` (19 %).
- `signal/artifact_removal.py` (13 %) and `plots/erp.py` (15 %).
- The one-off generator scripts `_create_10-*_locations.py` (0 %) count against
  the total.

**Proposed solution**
Add tests where the risk is highest, keep generator scripts out of the measurement,
and raise the gate after each step.

**Required changes**
- [ ] `tests.yml`: raise `--cov-fail-under` from 15 to 48.
- [ ] `pyproject.toml`: omit `**/_create_*_locations.py` from coverage.
- [ ] Neurofeedback pipelines: fit / predict / save–load tests.
- [ ] Connectivity metrics: tests on synthetic signals with known coupling.
- [ ] `artifact_removal`, and the CSP / ICA paths of `spatial_filtering`.

---

## K17 — Widen the quality gates

**Problem**
The blocking ruff step (`A`, `ANN`) covers only `signal/`, `graph/` and
`stimulation_hardware/`; `pyproject.toml` ignores `A` / `ANN` in the other layers.
The advisory whole-repo step reports 623 findings. Counts per layer without the
ignores (2026-12-22):

| Layer | `A` + `ANN` | `E`, `F`, `I`, `W`, `UP` |
|---|---|---|
| `core` | 961 | 259 |
| `widgets` | 1413 | 6 |
| `ml` | 214 | 39 |
| `plots` | 107 | 0 |
| `pipelines` | 78 | 125 |

The backbones also break the naming rules of `AGENTS.md` §5.1 (for example
`n_cha` instead of `n_channels`), which ruff does not check.

**Proposed solution**
Make one layer blocking at a time, cheapest first.

**Required changes**
- [ ] Per layer (`plots` → `pipelines` → `ml` → `core` → `widgets`): fix the
  findings, remove its per-file ignore, add it to the blocking step.
- [ ] Once the repo is clean, drop `continue-on-error` from the advisory step.
- [ ] `ml/torch_models/backbones/`: rename arguments to the §5.1 names
  (`n_cha` → `n_channels`, …); update the pipelines that build backbones.

---

## K18 — `TRCAPipeline` for VEP spellers

**Problem**
Template matching offers only CCA (`TMCCAPipeline`). TRCA spatial filters are the
usual alternative for c-VEP and SSVEP (the 1.x reference c-VEP decoder was
`TRCAGoldCodesClassifier`). `signal.TRCA` already exists.

**Proposed solution**
`vep_spellers/decoding/trca.py`: a direct `DecodingPipeline` subclass whose
`predict` returns the cumulative `(n_cycles, n_commands)` score matrix, and whose
persistence stores the filter weights.

**Required changes**
- [ ] Module, settings builder and exports.
- [ ] End-to-end tests on synthetic c-VEP and SSVEP, plus a save–load round trip.
- [ ] API docs.

---

## K19 — Analysis modules for `vep_spellers` and `neurofeedback`

**Problem**
Only `motor_decoding/analysis.py` exists. Nothing computes speller ERPs / SNR or
neurofeedback diagnostics, although the renderers (`plots/erp.py`) and `signed_r2`
are there.

**Proposed solution**
Plain-function modules like `motor_decoding/analysis.py` (arrays in and out; no
class, no persistence, no matplotlib).

**Required changes**
- [ ] `vep_spellers/analysis.py` (`erp_epochs`, `erp_grand_average`,
  `signed_r2_map`, `ssvep_snr`) + tests.
- [ ] `neurofeedback/analysis.py` (baseline and feedback-trace diagnostics) + tests.

---

## K20 — Remove `cross_cwt`

**Problem**
`signal.transforms.cross_cwt` did not follow the signal shape contract (1-D in,
2-D out) and warned that its API would change. Nothing in the workspace called
it. Its magnitude is not normalized, so analyses report wavelet coherence
instead, and its `'phase'` mode smoothed the wrapped angle, which gave wrong
values near ±π.

**Proposed solution**
Remove it in 2.0 instead of porting it to the 4-D shape. Wavelet coherence can be
added later as a connectivity metric (see Ideas).

**Required changes**
- [x] `signal/transforms.py` and `signal/__init__.py`: remove the function and its
  exports.
- [x] `tests/signal/test_transforms.py`: remove its deprecation-warning test.
- [x] `CHANGELOG.md`: a *Removed* entry.

---

## K21 — Remove leftover files

**Problem**
Leftovers from the 2.0 refactor:
- `src/medusa/core/dataset.py`: the legacy `Dataset`. Nothing imports it, and 2.0
  dropped `Dataset`.
- `src/medusa/signal/spatial_filtering.py~`: an untracked editor backup.
- `docs/tutorials/artifact_rejection.ipynb.bak` and
  `docs/tutorials/model_train.csp.mi.mdl`: tracked, used by no notebook.
- The stale worktree `.claude/worktrees/wf_b8977945-f80-5` (August 2026).

**Proposed solution**
The user deletes them.

**Required changes**
- [x] Delete the files above.
- [x] `git worktree remove --force .claude/worktrees/wf_b8977945-f80-5`, then
  `git branch -d worktree-wf_b8977945-f80-5`. `--force` is needed: the worktree has
  8 modified files, all superseded (the `bwr_command_scores_corr` rename is in
  `2.0`) or rejected (the fractional template-lag experiment). Its commit
  `9035cb7` is already in `2.0`.

---

## K22 — Release setup

**Problem**
2.0.0 cannot be published yet: no trusted publisher is configured, there has been no
TestPyPI run, no checks are required, and `2.0` is not merged into `main` (which
still holds an old 1.x snapshot; 1.x maintenance lives on `1.4`).
`publish.yml` and `docs.yml` already implement the release flow.

**Proposed solution**
Do the one-time setup on GitHub and PyPI, and run a TestPyPI cycle before the real
release.

**Required changes**
- [ ] Trusted publishers on PyPI and TestPyPI for `publish.yml`.
- [ ] One TestPyPI run; install from TestPyPI into a clean environment. This is
  also the first run of `publish.yml` with the bumped artifact actions.
- [ ] Branch protection on `2.0` and `main`. Require the checks by their job
  names: `pytest (ubuntu-latest, py3.13)`, `pytest (windows-latest, py3.13)`,
  `pytest (macos-latest, py3.13)`, `ruff`,
  `headless smoke (linux, py3.13, core only)`, `docs-build`. When the macOS job
  gets no runner, re-run it.
- [ ] Check that `main`'s 3 commits missing from `2.0` (10-20 montage fix) are on
  `1.4`; then merge `2.0` into `main`.
- [ ] `mkdocs.yml`: set `edit_uri` to `edit/main/docs/` and `extra.colab.branch`
  to `main`.

**Dependencies**
- K11.

---

## K23 — Migrate ecosystem consumers to 2.0

**Problem**
2.0 breaks every consumer:
- medusa-platform: pipelines move to `DecodingPipeline` / `select_commands`, the
  `SettingsTree` API is new, and `TimeViewer` is split into `TimeLineViewer` /
  `TimeHeatmapViewer`.
- medusa-analyzer, medusa-tutorials, medusa-docs: import rewrites.
- medusa-installer: pin `medusa-kernel>=2,<3`.

**Proposed solution**
This touches three or more repos, so the umbrella entry belongs in the root
`TODO.md` (`../AGENTS.md` §5.3), with one mirror entry per consumer.

**Required changes**
- [ ] Open the root entry and the mirror entries (P, A, T, D, I).
- [ ] Each consumer migrates and pins `>=2,<3`.

**Dependencies**
- K22: a published 2.0 (or a release candidate) to pin against.

---

## Ideas (not planned for 2.0)

Each needs a problem statement before it becomes an entry.
- `core/data`: lazy out-of-RAM HDF5 reads, resume-append, a one-shot path for
  non-`Signal` arrays, per-stream buffer size, several coordinate systems.
- `signal`: a NumPy-vectorised multiscale median for LZC.
- `signal/metrics/connectivity`: wavelet coherence (time–frequency connectivity
  between channel pairs), built on the complex CWT coefficients that
  `cwt_spectrogram` computes. It would replace the removed `cross_cwt` (K20).
- `graph`: split into `metrics/<family>/` + operations once there are more
  operations.
- `ml`: `TorchRegressor` + an MSE task; a self-supervised task; Hugging Face Hub
  persistence.
- `plots`: a render-only `plot_spectrum`; live update modes (`append()`,
  `set_window()`, blitting).
- `pipelines`: `anesthesia/` (port from 1.x or drop); more domains on demand.
