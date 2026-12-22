# TODO — medusa-kernel

What is left before 2.0 (a breaking release, no 1.x back-compatibility) can ship,
plus known follow-ups.

> Component context: [`AGENTS.md`](AGENTS.md). Global conventions: [`../AGENTS.md`](../AGENTS.md).

IDs start at K11 (K1–K10 were an earlier plan).

## Tracking table
| ID | Title | Impact | Effort | Status |
|----|-------|--------|--------|--------|
| K11 | Get CI green on `2.0` | High | Low | In progress |
| K13 | `degree` returns half the strength of symmetric graphs | High | Low | Pending (decision) |
| K14 | Bring `AGENTS.md` up to date | Medium | Medium | Pending |
| K15 | `ml/cross_validation.py` and `ml/metrics.py` | Medium | Medium | Pending (decision) |
| K16 | Test coverage: close the gaps, raise the CI gate | High | Medium | Pending |
| K17 | Widen the quality gates | Medium | High | Pending |
| K18 | `TRCAPipeline` for VEP spellers | Medium | Medium | Pending |
| K19 | Analysis modules for `vep_spellers` and `neurofeedback` | Medium | Medium | Pending |
| K20 | `cross_cwt` to the TFR shape contract | Low | Medium | Pending |
| K21 | Remove leftover files | Low | Low | Pending (user) |
| K22 | Release setup | High | Low | Pending (external) |
| K23 | Migrate ecosystem consumers to 2.0 | High | High | Pending |

---

## K11 — Get CI green on `2.0`

**Problem**
The `tests` workflow has failed on `2.0` since 2026-06-30. The workflow fixes are
pushed (`0da9f36`: branch triggers, Qt libraries on Linux). On that run,
Linux gets past test collection, but Ubuntu and Windows still fail in the test step:
four tests that expected old behaviour are fixed locally but not yet committed.
macOS did not run (GitHub had no runner available).

**Proposed solution**
Commit and push the test fixes, then confirm that every job is green.

**Required changes**
- [ ] Commit and push the updated `tests/core/test_settings_tree.py` and
  `tests/pipelines/bci/vep_spellers/test_bwr_target_fs.py`, and the workflow
  triggers switched from `master` to `main` (the branch was renamed on 2026-12-22).
- [ ] Confirm that `test` (3 OS), `lint`, `headless` and `docs-build` are green.
- [ ] Enable GitHub Pages on the `gh-pages` branch (Settings → Pages; manual).
- [ ] Bump `actions/checkout` and `astral-sh/setup-uv` (both warn that Node.js 20
  is deprecated).

---

## K13 — `degree` returns half the strength of symmetric graphs

**Problem**
For a symmetric matrix, `degree` divides by 2 (`__aux_symm_triu`), so each node of a
triangle gets 1 instead of 2. This comes from 1.x. Effects:
- `participation_coefficient` leaves its [0, 1] range (−3 on two bridged
  triangles). A strict `xfail` test pins it
  (`test_participation_coefficient_of_bridged_triangles`).
- Nodal `density` is k / (N(N−1)) instead of k / (N−1). Global density is right
  only because of the halving.
- `assortativity` is not affected (a correlation does not change with scale).
- Consumers: `ConnectivityNFTPipeline` (`strength` feature) and the 1.x `itaca_mi`
  app in medusa-platform.

**Proposed solution**
Return the textbook strength (sum of each node's weights; in + out for directed
graphs, as in BCT), and adjust `density` to match.
Alternative: keep the 1.x value, document it, and give `participation_coefficient`
the full row sums.

**Required changes**
- [ ] `graph/degree.py`: drop the `/ 2`.
- [ ] `graph/density.py`: global = edges / (N(N−1)/2) undirected, edges / (N(N−1))
  directed; nodal = k / (N−1).
- [ ] Remove the `xfail` mark; add golden tests for `degree` and nodal `density`.
- [ ] `ConnectivityNFTPipeline`: check its `reference` modes (a ratio is unchanged,
  a difference doubles).
- [ ] `CHANGELOG.md`: list it under **Changed**.

**Open questions**
- Textbook values, or continuity with 1.x?
- The anti-symmetric branch (`-np.sum(W, axis=0)`) and the directed density
  normalisation have not been checked.

---

## K14 — Bring `AGENTS.md` up to date

**Problem**
`AGENTS.md` no longer matches the code:
- §2 has no `pipelines/` row. The pipeline architecture is described only in
  `src/medusa/pipelines/TODO.md`, a design log that is partly stale (it still
  describes the dropped MI + NFT merge).
- §9 lists an `EEGNet` backbone, `ml/cross_validation.py` and `ml/metrics.py`. None
  of them exist (see K15).
- The sections do not follow the workspace template (`../AGENTS.md` §5.1).

**Proposed solution**
Restructure `AGENTS.md` to the template, describe the current state of
`pipelines/`, then retire `pipelines/TODO.md`.

**Required changes**
- [ ] `AGENTS.md`: template sections; a `pipelines/` row in §2 and a `2.bis`
  section on the pipeline architecture.
- [ ] `AGENTS.md` §9: remove `EEGNet`; describe `cross_validation` / `metrics` only
  once they exist.
- [ ] The user deletes `src/medusa/pipelines/TODO.md` (its open items are K18 and
  K19).

---

## K15 — `ml/cross_validation.py` and `ml/metrics.py`

**Problem**
Both were planned but never started; `medusa.ml` holds only `torch_models/`.
Pipelines have their own `leave_one_recording_out` (`pipelines/base.py`), which
yields recordings, not indices.

**Proposed solution**
`cross_validation.py`: splitters on sklearn's `split()` protocol that return
indices (leave one recording / session / subject out, with groups from `BidsInfo`).
`metrics.py`: thin `sklearn.metrics` wrappers, only where they add something.
Alternative: drop both and point users to `sklearn.model_selection.LeaveOneGroupOut`.

**Required changes**
- [ ] Decide: build or drop.
- [ ] If built: modules with `__all__` and tests in `tests/ml/`;
  `leave_one_recording_out` reuses the splitter.
- [ ] `AGENTS.md` §9 matches the decision (K14).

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
The blocking ruff step (`A`, `ANN`) covers only `signal/` and `graph/`;
`pyproject.toml` ignores `A` / `ANN` in the other layers. The advisory whole-repo
step reports 623 findings. Counts per layer without the ignores (2026-12-22):

| Layer | `A` + `ANN` | `E`, `F`, `I`, `W`, `UP` |
|---|---|---|
| `core` | 961 | 259 |
| `widgets` | 1413 | 6 |
| `ml` | 214 | 39 |
| `plots` | 107 | 0 |
| `pipelines` | 78 | 125 |
| `stimulation_hardware` | 0 | 0 |

`docs.yml` also builds without `--strict`, although the strict build is now clean.

**Proposed solution**
Make one layer blocking at a time, cheapest first.

**Required changes**
- [ ] `tests.yml`: add `src/medusa/stimulation_hardware` to the blocking step
  (already clean).
- [ ] `docs.yml`: `uv run mkdocs build --strict`.
- [ ] Per layer (`plots` → `pipelines` → `ml` → `core` → `widgets`): fix the
  findings, remove its per-file ignore, add it to the blocking step.
- [ ] Once the repo is clean, drop `continue-on-error` from the advisory step.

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

## K20 — `cross_cwt` to the TFR shape contract

**Problem**
`cross_cwt` accepts only 1-D signals, while `cwt_spectrogram` already returns
`(n_segments, n_frequencies, n_times, n_channels)`.

**Proposed solution**
Accept `(n_segments, n_samples, n_channels)` pairs via `check_data_dims`, loop over
segments × channels, and return the 4-D TFR (squeezed back for 2-D input).

**Required changes**
- [ ] `signal/transforms.py`: `cross_cwt` and its docstring.
- [ ] Tests in `tests/signal/test_transforms.py`.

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
- [ ] Delete the files above.
- [ ] `git worktree remove .claude/worktrees/wf_b8977945-f80-5`, then delete the
  branch `worktree-wf_b8977945-f80-5`.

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
- [ ] One TestPyPI run; install from TestPyPI into a clean environment.
- [ ] Branch protection on `2.0` and `main`: require `test`, `lint`, `headless`,
  `docs-build`.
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
- medusa-platform: pipelines move to `DecodingPipeline` / `VEPCommandDecoder`, the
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
- `graph`: split into `metrics/<family>/` + operations once there are more
  operations.
- `ml`: `TorchRegressor` + an MSE task; a self-supervised task; Hugging Face Hub
  persistence.
- `plots`: a render-only `plot_spectrum`; live update modes (`append()`,
  `set_window()`, blitting).
- `pipelines`: `anesthesia/` (port from 1.x or drop); more domains on demand.
