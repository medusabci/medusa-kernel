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
| K24 | One naming convention across the package | High | High | Agreed |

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

Also, 17 source files start with a UTF-8 byte-order mark and the others do not.

These fixes change no public name, so K17 does not block 2.0.0. Naming is K24.

**Proposed solution**
Make one layer blocking at a time, cheapest first.

**Required changes**
- [ ] Per layer (`plots` → `pipelines` → `ml` → `core` → `widgets`): fix the
  findings, remove its per-file ignore, add it to the blocking step.
- [ ] Once the repo is clean, drop `continue-on-error` from the advisory step.
- [ ] Remove the byte-order mark from the 17 files.

**Dependencies**
- K24 first: its renames rewrite the same signatures that the `ANN` fixes annotate.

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

## K24 — One naming convention across the package

**Problem**
The same concept has several names, and names are built in different ways, so
the API cannot be guessed without the docs. A survey of the public signatures,
attributes and settings keys (2026-12-22, `core/legacy/` excluded) found:
- **Synonyms for one concept.**
  - Channel labels: `cha_labels`, `ch_labels`, `ch_names`, `channel_names`, `l_cha`.
  - Channel count: `n_channels`, `n_cha`, `ncha`, `in_channels`.
  - Random seed: `seed`, `random_state`, `rng`.
  - Learning rate: `lr`, `learning_rate`. Dropout: `drop_prob`, `dropout_rate`.
  - Frequency interval: `band`, `freq_range`, `psd_freq_range`, `norm_range`.
  - Others: `recording` / `rec`; a segmented array `signal` / `data` / `epochs` /
    `segments`; an adjacency matrix `W` (`graph/`) / `adjacency` (`plots/`).
- **One name for several concepts.**
  - `window` is a taper name (`power_spectral_density`), a `(start, end)`
    interval in seconds (`motor_decoding.analysis`) and a smoothing length (ERP
    viewer).
  - `segment` is the array axis everywhere except in `power_spectral_density`,
    where it is a fraction of `n_samples`.
- **Units in three styles**: `w_segment_t`, `baseline_t` (seconds), `scales_ms`
  (milliseconds), `temp_scales_samples` (samples).
- **Abbreviations**: `cha`, `chs`, `cmd`, `cmmds`, `samp`, `temp`, `filt`,
  `dil`, `inc`, `sel`, `pol`, `interp`, `clf`, `lp`, … A prototype of the check
  below flags 76 parameter names (226 places), 41 attributes (86) and 17 settings
  keys.
- **Mixed patterns.**
  - Display toggles: `show_labels` next to `legend`, `colorbar`, `contour`.
  - Fitted state: `classes_` next to `mixing_matrix` and `patterns`;
    `is_fitted` next to `is_fit`.
  - Classes: `BidsInfo` next to `BWRLDAPipeline`; the class `GOLD_CODES`.
  - Plot pairs: `plot_topography` / `TopographicPlot`, `plot_timeline` /
    `TimeLinePlot`.
  - Exceptions: `TorchNotInstalled` and `ChannelNotFound` have no `Error` suffix.
  - Modules: `graph/betweeenness_centrality.py` (a typo) defines `betweenness`.
- **`AGENTS.md` §5.1 covers only 10 concepts and contradicts itself.** It
  prescribes `filt_method` (an abbreviation). It also says no function takes a
  list of bands, but the TM settings builders take `bands`.

Settings keys, `SpellerData` fields and events columns are stored in files, so a
rename after 2.0.0 breaks saved pipelines and recordings.

**Proposed solution**
Write the convention once, as rules plus a vocabulary. Apply it to the whole
package before 2.0.0, and enforce it in CI.

Rules (how a name is built):
1. Full English words in `snake_case`. Abbreviations come only from a closed
   list: `fs`, `n_`, `idx`, and method acronyms (`psd`, `cwt`, `erp`, `ica`,
   `csp`, `cca`, `trca`, `lda`, `car`, `itr`, `bwr`, `tm`, `nft`, `ssvep`,
   `cvep`).
2. Names are `<object>_<property>`: `channel_labels`, `sensor_color`,
   `trace_width`, `baseline_window`. Only three prefixes exist: `n_` (a count),
   `is_` / `has_` (a state) and `show_` (a display toggle). So `legend`,
   `colorbar`, `contour` and `label_axes` become `show_legend`,
   `show_colorbar`, `show_contour` and `show_axis_labels`.
3. Singular for one item, plural for a collection: `band` / `bands`,
   `channel_idx` / `channel_idxs`.
4. Time is in seconds, frequency in Hz and angles in degrees; the unit never
   appears in the name. A length measured in samples ends in `_samples`.
5. Intervals:
   - a `(start, end)` time interval is `<what>_window` (never bare `window`);
   - a frequency interval is `band` or `<what>_band`;
   - a value interval is `<what>_range`.
6. Choices:
   - an algorithm is `method` or `<thing>_method`;
   - a kind is `<thing>_type`;
   - a layout is `<thing>_format`;
   - an appearance is `<element>_style`.

   There is no bare `mode`.
7. A concept has one name everywhere it appears: parameter, attribute, settings
   key, events column and docstring.
8. Fitted state ends in `_`, as in scikit-learn, and `is_fitted` reports it.
   This includes the `signal/` estimators (`CSP`, `ICA`, `CCA`, `TRCA`).
9. Classes:
   - CapWords, with acronyms in capitals (`BIDSInfo`);
   - a suffix for the role: `Pipeline`, `Filter`, `Plot`,
     `Viewer` / `Window` / `Widget`, `Generator`, `Classifier`, `Task`, `Block`;
   - exceptions end in `Error`.
10. Functions:
    - a noun for what they return (metrics, transforms, `<preset>_settings`);
    - a verb first for an action (`segment_signal`, `select_commands`);
    - `plot_<stem>` pairs with `<Stem>Plot`;
    - a module is named after its main function.

Vocabulary choices:
- A random seed is `random_state` (an int or a `numpy.random.Generator`), as in
  scikit-learn. It replaces `seed` and `rng`.
- The input of `graph/` functions is `adjacency`, as in `plots/`. It replaces `W`.

Kept as they are:
- Names fixed by a third-party protocol: `X` and `y` in scikit-learn
  estimators, `forward(x)` and `batch_idx` in torch / Lightning, and Qt overrides
  such as `eventFilter`.
- Names passed straight to Matplotlib: `ax`, `cmap`, `clim`, `alpha`, `dpi`.

Enforcement:
- `tests/test_naming.py` reads the source with `ast`, so it also checks the torch
  modules in CI (which has no torch). It fails on a banned name or word in a
  public signature, a public attribute or a settings key, and its message names
  the replacement.
- ruff `N` (pep8-naming) in the blocking step, without `N806` (local
  variables), and with the protocol names allowed: 70 findings today.

**Required changes**
- [ ] `AGENTS.md` §5.1: replace the table with the rules and a vocabulary table
  (one row per concept: name, type, unit, never).
- [ ] `tests/test_naming.py`, starting with a list of today's violations. It fails
  on a new violation and on a listed one that is already fixed, so the list only
  shrinks and CI stays green during the renames.
- [ ] ruff `N`: add each layer to the blocking step of `tests.yml` once it is
  clean, as for `A` / `ANN`.
- [ ] Rename one layer per commit until the check passes: `core` → `signal` →
  `graph` → `stimulation_hardware` → `ml` → `pipelines` (settings keys too) →
  `plots` → `widgets`.
  - In `ml/`, the backbones: `n_cha` / `ncha` / `in_channels` → `n_channels`,
    `input_samples` → `n_samples`.
  - Update the pipelines that build backbones.
- [ ] `core/legacy/convert.py`: write the new settings keys and `SpellerData`
  fields.
- [ ] `tests/`, `examples/` and the `docs/tutorials/` notebooks. Run every example
  and notebook once, because the docs build does not execute them.
- [ ] `CHANGELOG.md`: one *Changed* entry with the rename table.

**Dependencies**
- Before K22 (the 2.0.0 release): after it, renames break saved files.
- Before K23: consumers migrate once, to the final names.
- Before K17: both touch the same signatures.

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
