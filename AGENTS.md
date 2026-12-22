# medusa-kernel

The Python library of the MEDUSA© ecosystem (PyPI: `medusa-kernel`): signal processing,
machine learning, a BIDS-aligned data model and BCI decoding pipelines. Consumed by
medusa-platform, medusa-analyzer, medusa-tutorials and researchers' own scripts.

> Workspace context: [`../AGENTS.md`](../AGENTS.md). Improvement plan: [`TODO.md`](TODO.md).
> Cross-cutting improvements: [`../TODO.md`](../TODO.md).

This file is the single source of truth for how the codebase is organized and the
rules every contribution follows.

---

## 1. Purpose and scope

- **Is:**
  - A library of reusable building blocks for biomedical signals (EEG, MEG, ECG, EMG,
    EOG, NIRS): array operations, signal metrics, graph metrics, a data model for
    recordings, machine-learning estimators, Matplotlib plots, and a small set of
    reusable PySide6 tools.
  - Ready-to-use decoding pipelines for BCI paradigms (`pipelines/`), built from those
    blocks. The array layers below `pipelines/` assume no experimental paradigm.
  - Cross-platform by construction: pure Python, no compiled extensions, one universal
    wheel. It must run the same on Linux, macOS and Windows; any OS-specific assumption
    is a defect (the one exception is device control in `stimulation_hardware/`, §2.2).
- **Is not:**
  - An application. The desktop app is medusa-platform; the offline analysis GUI is
    medusa-analyzer.
  - A BIDS dataset reader or writer, or a `Dataset` manager. The data model is
    BIDS-aligned so that external tools can emit BIDS, but the kernel does not read or
    write BIDS dataset trees.
  - A model-development or hyperparameter-search framework. It applies models and can
    train a given architecture on new data; pre-trained weights come from outside.
  - An acquisition layer (LSL and device transports live in medusa-platform), or a
    library for imaging or genetics data.
  - A source of visual identity. Colors, fonts and stylesheets come from `medusa-style`.

---

## 2. Architecture

```
medusa-kernel/
├── src/medusa/                ← the package (src layout)
│   ├── core/                  ← data model, serialization, schema, settings trees, utils
│   ├── signal/                ← time-series operations (root) + metrics/ (signal → scalar/vector)
│   ├── graph/                 ← graph metrics over weighted adjacency matrices
│   ├── stimulation_hardware/  ← models of the devices that present stimuli (display/)
│   ├── ml/                    ← estimators; deep learning in torch_models/ (torch-gated)
│   ├── pipelines/             ← trainable decoding pipelines for BCI paradigms (§2.bis)
│   ├── plots/                 ← Matplotlib renderers
│   └── widgets/               ← PySide6 tools (the only Qt code)
├── tests/                     ← mirrors src/medusa/
├── docs/                      ← MkDocs site: API pages from docstrings + tutorials/ notebooks
├── examples/                  ← runnable scripts; examples/data/ holds small real recordings
└── .github/workflows/         ← tests.yml, docs.yml, publish.yml (§7, §8)
```

Top-level packages, in dependency order:

| Package | Responsibility |
| --- | --- |
| `core/` | Foundation everything else depends on: the runtime data model (`core/data/`), serialization, the recording schema, configuration trees, and shared utilities. |
| `signal/` | Operations on time-series arrays (signal → signal) at the root, and metrics (signal → scalar/vector) under `signal/metrics/`. |
| `graph/` | Graph-theoretic metrics over weighted adjacency matrices. |
| `stimulation_hardware/` | Models of the hardware that presents stimuli (`display/`, …): when and how a stimulus reaches the participant. NumPy only; pipelines may use it, never the reverse. |
| `ml/` | scikit-learn–style machine-learning and deep-learning estimators. |
| `pipelines/` | Trainable, saveable decoding pipelines per application domain (`bci/vep_spellers`, `bci/motor_decoding`, `bci/neurofeedback`). Uses `core`, `signal`, `graph`, `ml` and `stimulation_hardware`; never Qt. |
| `plots/` | Matplotlib visualizations. |
| `widgets/` | PySide6 GUI tools — the only place Qt is used. |

A package imports only the packages above it in this table. The few upward imports
are function-local (§10).

Three abstraction levels, and new code must clearly belong to one:

1. **Array operations** — `signal/`, `signal/metrics/`, `graph/`. NumPy in,
   NumPy out; stateless functions, or stateful estimators following the
   scikit-learn `fit` / `transform` convention.
2. **Domain types** — `core/data/`. The runtime objects that structure data for
   persistence and metadata (`Signal`, `ChannelSet`, `Recording`, `Events`).
3. **Paradigm workflows** — `pipelines/`. Classes that wire level-1 functions and
   `ml/` estimators into one trainable decoder per application (§2.bis).

### 2.1 Functional design

**Processing routines are free functions, not methods on data containers.** A
filter is `frequency_filtering.IIRFilter(...).fit_transform(signal, fs)`, never
`eeg.filter(...)`. Every input a routine uses appears in its signature — an
array, a sampling rate, a channel set, a few parameters — and it returns arrays
or scalars.

This buys three properties that the whole library depends on:

- **Transparency.** No hidden reads from a container's attributes, which makes
  debugging, unit testing, and partial reuse straightforward.
- **Flexibility.** A function sees only an array plus its parameters, so the same
  filter or metric works on any modality or on synthetic data.
- **Separation of concerns.** Data containers describe *what was recorded*;
  functions decide *what is done with it*. The two evolve independently.

When contributing: write new processing, metric, and transform code as free
functions (or `fit`/`transform` estimators) over arrays. Data containers never
host a processing API.

### 2.2 Package organization

- **Group by data type, not by action.** Top-level packages (`signal/`,
  `graph/`, and any future `image/`, `video/`) are named after the data they
  operate on; operations and metrics live one level down. A new data type slots
  in as a sibling package.
- **Hardware models are grouped by device.** `stimulation_hardware/` is the one
  top-level package named after hardware, not data. Each device type is a
  subpackage (`display/`, later `audio/`), with one flat module per topic
  (`display/raster.py`). It describes the device; applying it to a paradigm
  (e.g. correcting speller onsets) belongs to that paradigm's pipeline.
  Controlling the device needs the operating system (e.g. `display/screens.py`),
  so that code is the one exception to "no OS-conditional imports": each OS
  gets a private backend module (`_screens_windows.py`), imported when a
  function is called, never at import time. The public module keeps one API,
  and an unsupported OS raises `NotImplementedError`.
- **Within a data-type package:** operations are flat at the root (signal →
  signal), metrics live under `metrics/<family>/` (signal → scalar/vector).
  `transforms.power_spectral_density` is an operation; `metrics/spectral/band_power`
  is a metric.
- **Metric families are organized by the question they answer**, not by lineage:
  - `spectral/` — which frequencies? (`band_power`, `median_frequency`, `spectral_edge_frequency`)
  - `nonlinear/` — how regular/structured? (sample & multiscale entropy, Shannon spectral entropy, Lempel-Ziv complexity, central tendency measure)
  - `discriminability/` — class separation? (`signed_r2`)
  - `connectivity/` — channel relations? (`aec`, `iac`, `pli`, `plv`, `wpli`)

  Placement follows the question: `shannon_spectral_entropy` lives in
  `nonlinear/` (it is an entropy) even though it is computed from a PSD.
- **Three names prevent kitchen-sink modules:** `core/schema.py` (on-disk format
  contract) ≠ `core/settings_tree.py` (runtime configuration tree) ≠ `core/data/`
  (runtime domain types).

---

## 2.bis Pipelines (`pipelines/`)

A pipeline is a **thin, opinionated preset**: it wires `signal/` and `ml/` building
blocks into a ready-to-use decoder for one application, with sensible defaults. It is
not the reusable abstraction. Anything general belongs below it, as a free function in
`signal/` or an estimator in `ml/`. There is no composition layer (no algorithm graph,
no wrappers, no `configure` / `build` lifecycle).

### Two layers

- **Layer 1 — `DecodingPipeline`** (`pipelines/base.py`): EEG → one score per segment,
  for every paradigm. It is trainable, stateful and saveable.
  - Configuration comes from the `Configurable` mixin (`core/settings_tree.py`). A class
    declares its schema once in `default_settings()`; the instance owns a live,
    editable tree (`pipe.settings`, which a GUI edits in place) and reads its values as
    `pipe.cfg`. There is one constructor: `Cls(settings=None, **overrides)` takes a
    tree, a dict or keyword overrides, all validated.
  - Offline: `fit(recordings)`, `predict(recording)`, and `check_consistency(recording)`,
    which `fit` calls on every recording (it replaces the 1.x `ConsistencyChecker`).
    Online (optional): `fit_online`, `predict_online`, `reset_online`.
  - It is **stateful**: `fit` continues from the model the pipeline holds, and
    `restart()` makes it untrained again (`settings.reset()` is the separate call for
    the configuration).
- **`TorchPipeline`** (`pipelines/torch_base.py`, torch-gated): the base for pipelines
  whose model is a `TorchClassifier`. It owns the model lifecycle (`restart`,
  `reset_head`, `set_backbone`), the training profile setting
  (`classifier.training.profile`: `train` / `finetune` / `custom`), the shared
  training settings, and persistence. A subclass supplies its feature path and
  `_build_backbone(cfg, X)`.
- **Layer 2 — `select_commands`** (VEP spellers only): scores → commands. A pure,
  stateless function: after each cycle it takes the argmax of the cumulative score row
  over the commands available in that trial. Layer 1 already does the paradigm-specific
  accumulation, so Layer 2 has no paradigm logic and no fitting.

`predict` returns a bare ndarray of scores, never commands. Whether the output is
discrete or continuous is pipeline metadata, not a type or a directory.

### Domain packages (`pipelines/bci/`)

Each package is named for its application:

| Package | Paradigms | Pipelines | `predict` returns |
| --- | --- | --- | --- |
| `vep_spellers/` | c-VEP, SSVEP, ERP/P300 | `BWRLDAPipeline`, `BWREEGInceptionPipeline`, `TMCCAPipeline` | cumulative `(n_cycles, n_commands)` score matrix: one row per cycle event, summed over that trial's cycles so far |
| `motor_decoding/` | motor imagery, motor execution | `MICSPLDAPipeline`, `MIEEGInceptionPipeline`, `MIEEGSymPipeline` | per-trial class scores `(n_trials, n_classes)` (the final output) |
| `neurofeedback/` | band-power and connectivity feedback | `PowerNFTPipeline`, `ConnectivityNFTPipeline` | continuous `(n_windows,)` feedback trace; `fit` is an unsupervised baseline calibration |

- `vep_spellers/` holds the speller model: a per-command codebook
  `(n_commands, n_frames)` and its generators (`encoding.py`: row-column, frequency,
  m-sequence, Gold, random), and `SpellerData` / `CommandInfo` (`data.py`, stored in
  `Recording.experiment`). It has two scoring families: bit-wise reconstruction (BWR:
  classify each code frame, then correlate the frame scores with each code) and
  template matching (TM: average each command's cycles, then compare with a reference).
  `TMCCAPipeline`'s `reference.mode` is `synthetic_harmonics`, `calibrated_template`
  or `mixed_harmonics_template`.
- Trial paradigms share one event contract, `bci/trial_events.py`: one `Events` row per
  trial (`onset` = trial start, columns `trial_idx` and `label`). They need no data
  class.
- Shared helpers: `bci/performance.py` (`itr`), `bci/_filtering.py` (filter settings),
  `bci/_torch_backbones.py`.
- Offline analysis is plain functions in `<domain>/analysis.py` (arrays in, arrays out;
  no class, no persistence, no matplotlib). Only `motor_decoding/analysis.py` exists
  (ERD/ERS, spectrograms, discriminability); TODO.md K19.

### Conventions

- **One pipeline class per (strategy, classifier).** The classifier choice changes the
  preprocessing, so there is no `clf=` switch (`BWRLDAPipeline` and
  `BWREEGInceptionPipeline` are separate classes). Each pipeline subclasses
  `DecodingPipeline` (or `TorchPipeline`) directly; there are no strategy bases.
- **One module per pipeline.** A domain with several pipelines has a `decoding/`
  subpackage with one short module per pipeline plus a private `_common.py`.
- **Torch stays optional.** A torch pipeline lives in its own module, and the package
  re-exports it lazily (PEP 562 `__getattr__`), so `import medusa.pipelines.bci` stays
  torch-free.
- **Profiles are settings builders.** A paradigm preset is a function that returns a
  settings tree whose values are the defaults (`cvep_settings()`,
  `zerocal_ssvep_settings()`, `mseq_cvep_settings()`, …). There is no `profile=`
  argument and no profile registry.
- **No `Dataset`.** Pipelines train on an `Iterable[Recording]`; `load_recordings`
  yields them lazily. Cross-validation uses scikit-learn splitters (§3.3).
- **Duplication policy.** Accept thin duplication between presets; extract a shared
  chain into a free function on the third copy.
- **New domains** (for example `mental_state_decoding/`) are sibling packages with the
  same layout. Non-BCI domains (`sleep/`) would be siblings of `bci/`.

---

## 3. Key modules

### 3.1 The data model (`core/data/`)

The data model is BIDS-aligned and modality-by-channel. There are no per-modality
data classes; modality is a property of each channel.

- **`Signal`** — one acquisition stream: a 2-D `(n_samples, n_channels)` matrix
  with `fs`, a `ChannelSet`, and a `times` vector (always materialized; supports
  irregular or dropped-sample streams). A single `Signal` can mix channel types.
  Several devices/clocks become sibling `Signal`s, never a widened container.
- **`Channel` / `Sensor` / `ChannelSet`** — mirror the BIDS three-file split. A
  `Channel` is a data column with a BIDS channel type; a `Sensor` is a physical
  transducer with an optional 3-D position; a `ChannelSet` groups ordered
  channels and sensors with independent cardinalities, linked by `label`, plus a
  reference scheme (`reference_method ∈ {common, average, bipolar}`) and a
  coordinate system. It is built with a chainable, eagerly validated builder.
- **`Recording`** — one BIDS run: a `BidsInfo` identity, a dict of named
  `RecordingData` streams (`Signal` is the shipped type), parallel sidecars, an
  `Events` timeline, and free-form experiment metadata. All times are seconds
  against one shared origin.
- **`Events`** — a BIDS `events.tsv`-aligned timeline backed by a pandas
  `DataFrame`, with `onset` and `duration` always present.
- **`Recorder`** — live acquisition with an in-RAM ring buffer (sized in seconds)
  and optional crash-safe streaming to disk.

`core/data/eeg/` holds EEG-specific montage and coordinate helpers (standard
10-20 / 10-10 / 10-05 montages, label resolution, 3-D→2-D projection); the
generic `ChannelSet` delegates montage knowledge to it.

### 3.2 Other `core/` modules

- `core/settings_tree.py` — `SettingsTree`, the runtime configuration tree (JSON-only,
  `to_dict` / `from_dict`; `optional=True` items are how a setting spells "off"), and
  the `Configurable` mixin that pipelines build on.
- `core/serialization.py` and `core/schema.py` — persistence and the on-disk format
  (§6.3).
- `core/legacy/` — reads 1.x recordings (`legacy.recording.Recording.load`) and
  converts them to 2.0 (`legacy.convert.*_recording_to_v2`). Load-only.

### 3.3 Machine learning (`ml/`)

The kernel **applies** models; it is not a model-development or hyperparameter-
search framework. It can train a provided architecture from scratch on new data;
pre-trained weights come from outside.

- **Top-level `medusa.ml` exposes no names and imports no PyTorch**, so DSP-only
  and headless installs stay torch-free. All deep-learning code is under the
  torch-gated `ml/torch_models/`, imported on demand.
- **Three layers:** a plain `nn.Module` **backbone** (feature extractor, no head,
  exposing `backbone_features`, `input_layout`, and `get_config()`) → a
  PyTorch-Lightning **task** (loss + loop) → a scikit-learn **estimator**
  (`fit` / `predict` / `score` / `encode`). Estimators subclass
  `sklearn.base.BaseEstimator` plus the matching mixin, so `get_params`,
  `set_params`, and `clone()` work; there are no bespoke base ABCs.
- **One estimator per use case** — no head registries or hidden default heads.
  Heads and `classes_` are inferred from data at `fit` time. Neural-network
  modules live in `backbones/`; shipped backbones are `EEGInception`,
  `EEGInceptionV2`, and `EEGSym`.
- **Torch gating.** Importing `ml/torch_models/` runs `require_torch()`;
  estimator modules also run `require_lightning()`. A missing install raises
  `TorchNotInstalled` (an `ImportError` subclass) naming the recommended
  versions. Devices flow through `device=` into the Lightning `Trainer`; there is
  no global device state.
- **Portable persistence.** Estimators are `PickleableComponent`s saved as a
  `config + state_dict` bundle (estimator params, backbone `get_config()`, CPU
  `state_dict`, fitted head state) — never a raw module pickle — so a model
  fitted on GPU reloads on CPU and vice versa.
- **Cross-validation and metrics come from scikit-learn.** Use its splitters
  directly (`LeaveOneGroupOut`, `GroupKFold`, `StratifiedGroupKFold`); on a list
  of recordings, take groups from `r.bids` (subject, session, run).
  `pipelines.leave_one_recording_out` is the one shortcut. Add an
  `ml/cross_validation.py` only for a scheme scikit-learn lacks, on its `split()`
  protocol (yield index arrays, never copied data). There are no wrappers over
  `sklearn.metrics`; BCI-specific metrics (ITR) live in
  `pipelines/bci/performance.py`.

### 3.4 Visualization (`plots/`)

- Matplotlib only. Functions take **plain arrays** validated with
  `check_data_dims` (no `Signal` duck-typing); scalp plots take a `ChannelSet`
  for positions. The target `ax` is a required argument.
- One-shot `plot_*()` functions return `(ax, artists)`, where `artists` is a
  named dict; each has a paired stateful `*Plot` engine class whose `set_data()`
  mutates artists in place for interactive/animated use. Export with the free
  `save_figure`; `optimal_grid` lays out subplots.
- **Plots never run signal transforms.** A plot may reduce given data for display
  (e.g. a mean ± error band) but never computes an FFT, filter, or segmentation —
  callers pass precomputed arrays.

### 3.5 Styling and GUI (`widgets/`)

- **The kernel owns no visual identity.** All colors, fonts, colormaps, and Qt
  stylesheets come from the companion `medusa-style` package, the MEDUSA-wide
  styling source of truth (a core dependency). Plotting code calls it directly;
  importing `plots/` never mutates global matplotlib state, and per-call defaults
  remain overridable.
- **All Qt/PySide6 code lives only in `widgets/`.** The non-visual layers
  (`core`, `signal`, `graph`, `ml`, `pipelines`) are Qt-free; this is enforced by a
  headless import test and a dedicated CI job. Widget tools: a figure browser
  (`PlotVisualizer`), time-series/TFR viewers (`TimeLineViewer` for stacked traces,
  `TimeHeatmapViewer` for per-channel time-frequency heatmaps — sibling subclasses of
  a shared base), an ERP explorer (`ERPViewer` — temporal split/mean + spatial
  topography, exports incl. GIF), a recording metadata editor (`RecordingInspector`),
  and settings-tree editors. Each widget keeps Qt to interaction/layout and delegates
  drawing to Qt-free `plots/` engines. Widgets theme their application through
  `medusa-style`.

---

## 4. Dependencies and consumers

- **Depends on:**
  - `medusa-style` (MEDUSA's styling package; a core dependency, §3.5).
  - **Core (always installed):** NumPy, SciPy, scikit-learn, statsmodels, h5py,
    tqdm, PyWavelets, matplotlib, `bson`, `dill`, PySide6, and `medusa-style`.
    matplotlib and PySide6 are core, so the plotting and widget layers work without
    any extra.
  - **Extras:** `[dev]` (pytest, ruff, mypy, coverage/benchmark), `[docs]` (MkDocs
    toolchain), `[all]` = dev + docs.
  - **PyTorch is never a dependency or an extra.** Its wheels are coupled to the
    user's accelerator stack, so it is installed separately; the deep-learning
    estimators additionally need PyTorch Lightning. All deep learning uses
    PyTorch.
- **Consumed by:**
  - medusa-platform: BCI paradigms, settings, data structures, plots.
  - medusa-analyzer: signal, connectivity and graph metrics, plots, deep-learning
    models, BCI.
  - medusa-tutorials, and the `docs/tutorials/` notebooks in this repo.
  - medusa-installer: installs a pinned version into Platform's environment.
  - medusa-docs: documents the API per release.

  The consumers still import the 1.x API (`medusa.bci`, `medusa.components`,
  `medusa.meeg`, …), and 2.0 breaks all of them (TODO.md K23). Before you change a
  public function, search its consumers (`../AGENTS.md` §3).

---

## 5. Code conventions

### 5.1 Argument names

Use these names and types exactly; never the listed alternatives:

| Concept | Name | Type | Never |
| --- | --- | --- | --- |
| Input signal | `signal` | `NDArray` | `data`, `x`, `eeg`, `sig` |
| Sampling rate | `fs` | `float` | `sample_rate`, `freq`, int |
| Channels | `n_channels` | `int` | `n_cha`, `ncha`, `n_ch` |
| Segments | `n_segments` | `int` | `n_epochs`, `n_trials` |
| Samples / freqs / TFR frames | `n_samples` / `n_frequencies` / `n_times` | `int` | — |
| Frequency band | `band` | `tuple[float, float]` | `fband`, `target_band`, `freq_band` |
| Window / overlap fraction | `segment` / `overlap` | `float` | `*_pct` |
| Filter order / type / method | `order` / `btype` / `filt_method` | `int` / `Literal[...]` / `Literal[...]` | — |
| Normalization | `norm` | `Literal[...] \| Literal[False]` | separate `normalize` + `norm` |
| Power type | `power_type` | `Literal['absolute', 'relative']` | `type` |

`band` is always singular — no function takes a list of bands. `norm` is a single
argument (`False` = off, a string selects the method). **Never shadow built-ins**
(`type`, `filter`, `input`, `id`, `list`, `max`, `min`, `sum`).

### 5.2 Type annotations

- PEP 484 annotations on every public function and method, **in the signature
  only** — never repeated in the docstring `Parameters` block.
- Use `numpy.typing.NDArray` without a dtype; do not force `float64` (users often
  have `float32`, and forcing a dtype costs a copy). Annotate return types.
- Sanitize array inputs with `np.asarray(signal)` (zero-copy, dtype-preserving),
  not `np.array`.
- Do not use `from __future__ import annotations` (Python 3.13 evaluates
  annotations lazily).

### 5.3 Docstrings

- Use **NumPy-style docstrings** (`Parameters` / `Returns` / `Raises` / `Notes` /
  `References` / `Examples`).
- Keep docstrings **concise, direct, and information-dense**. Document behavior,
  assumptions, shapes, and non-obvious details; do not restate the implementation
  or obvious information.
- Document each array parameter's **canonical shape as the first line** of its
  description.
- `Raises` is mandatory when the function validates input.
- `Examples` is mandatory and must contain at least one **minimal, runnable
  snippet** using the current import path.
- Do not repeat type annotations from the function signature in `Parameters` or
  `Returns`.
- Prefer short descriptions and examples over lengthy explanations. Avoid
  redundant sections when they add no useful information.
- Use `check_data_dims` in `core/utils.py` as the canonical exemplar.

### 5.4 General

- Paths via `pathlib`; never `os.sep` or string concatenation with separators.
- Absolute imports from `medusa.<module>`. No OS-conditional imports (except the
  device backends in `stimulation_hardware/`, §2.2).

---

## 6. Public contracts

### 6.1 Public API rules

- **Every public module declares `__all__`.** Names not in `__all__`, and any
  underscore-prefixed name, are internal and free to change. Each package
  `__init__` re-exports its public symbols so both package-level and
  module-level imports work.
- **The top-level `medusa/__init__.py` is intentionally minimal:** a docstring
  and a runtime-resolved `__version__`, with `__all__ = ["__version__"]`. It does
  not flat-dump submodules and stays free of Qt and PyTorch imports, so
  `import medusa` is light and headless-safe. Functionality is reached through
  subpackages.
- **Import guarantees.** The non-visual layers (`core`, `signal`, `graph`, `ml`,
  `pipelines`) do not load Qt at import. Nothing imports torch until you import
  `ml/torch_models/` or access a torch-gated pipeline; without torch, those raise
  `TorchNotInstalled`.
- **Deprecation policy:** a symbol is marked with a `DeprecationWarning` for one
  minor release and removed in the next, via the helpers in
  `core/_deprecation.py`. `core/legacy/` is a load-only compatibility layer and
  is not covered by this policy.

### 6.2 Signal shape contract

Signal arrays are channels-last, with these canonical representations:

| Representation | Shape |
| --- | --- |
| Time-domain | `(n_segments, n_samples, n_channels)` |
| Power spectral density | `(n_segments, n_frequencies, n_channels)` |
| Time–frequency | `(n_segments, n_frequencies, n_times, n_channels)` |

`n_segments ≥ 1`; `n_times` (hop-compressed TFR frames) ≠ `n_samples`. Always use
the term **segment**, never "epoch".

Every function that accepts a signal array validates and promotes it at entry
with `check_data_dims`:

```python
def check_data_dims(data: NDArray, rep_type) -> tuple[NDArray, tuple[int, ...]]
```

- `rep_type` is one of six literals: `'time'` (2-D), `'time_segments'` (3-D),
  `'freq'` (2-D), `'freq_segments'` (3-D PSD), `'time_freq'` (3-D),
  `'time_freq_segments'` (4-D TFR). Unknown values raise `ValueError`.
- It returns `(out, inserted)`: the array promoted to canonical ndim, and the
  tuple of axis positions that were inserted. Promotion emits a `UserWarning`
  only when axes are added. Dtype is preserved (`np.asarray`).
- **`rep_type` is internal.** Each function hardcodes the one it needs; it is
  never a user-facing argument.
- **2-D streaming convention.** Single-segment functions accept
  `(n_samples, n_channels)`, promote internally, and squeeze the inserted axes
  back out before returning, so the caller's ndim is preserved:
  `np.squeeze(out, axis=inserted) if inserted else out`.

### 6.3 Serialization and recording format

- **Components persist through `core/serialization.py`.** A serializable type
  inherits `SerializableComponent` and implements `to_serializable_obj` /
  `from_serializable_obj`; it can be written to `bson`, `json`, or `mat`. Types
  whose state is not cleanly serializable inherit `PickleableComponent` (a
  portable `dill` bundle). `.mat` round-trips losslessly.
- **`Recording` adds HDF5.** It overrides `save` / `load` to support `h5` / `hdf5`
  (chunked, gzip-compressed, append-friendly) in addition to the universal
  formats, and defers everything else to the base class. The format is taken from
  the path extension unless overridden.
- **Schema versioning.** `core/schema.py` defines `SCHEMA_VERSION`, stamped into
  every serialized dict, and `validate_recording_dict`. Older or missing versions
  are reported as unsupported; newer versions prompt an upgrade. Forward
  migrations (`n → n+1`) are added by the release that introduces the change.

### 6.4 Pipeline files and settings

- `DecodingPipeline.save(path)` writes one `dill` file (highest protocol) that holds
  the class name and the pipeline's bundle: `settings.to_dict()` plus the fitted
  state. `DecodingPipeline.load(path)` rebuilds the right class without you naming
  it. Nested torch estimators go through `pack_pickleable`, so a pipeline trained
  on GPU loads on CPU.
- A `SettingsTree` round-trips through JSON-compatible dicts (`to_dict` /
  `from_dict`), the form an application stores or edits.

### 6.5 Contracts consumed

- `medusa-style`: `current_theme()` returns a `Palette`; its `mpl` and `qt`
  submodules style Matplotlib and Qt.
- PyTorch and PyTorch Lightning, installed by the user (§4).
- The 1.x on-disk recording format, read by `core/legacy/`.

---

## 7. Tests and CI

- Tests live in `tests/`, mirroring `src/medusa/`, and run with
  `--import-mode=importlib` (so they test the installed package, not the source
  tree). Markers: `benchmark` (opt in with `-m benchmark`) and `torch` (skipped when
  PyTorch is missing).
- CI runs the widget tests with `QT_QPA_PLATFORM=offscreen`.
- `.github/workflows/tests.yml`:
  - `pytest` on Linux, Windows and macOS × Python 3.13, with coverage uploaded to
    Codecov and a gate (`--cov-fail-under=15`). CI has no torch, so torch tests skip.
  - `ruff`: blocking `A` + `ANN` on `signal/`, `graph/` and `stimulation_hardware/`
    (the layers held to the full convention set); advisory on the whole repo.
  - `headless`: a plain `pip install .` must not pull torch, and the non-visual core
    must import without loading Qt (`tests/test_headless_imports.py`).
- `.github/workflows/docs.yml`: `mkdocs build --strict` (a warning fails the build).
- Coverage is about 50 % without torch. The gaps and the plan to raise the gate are in
  TODO.md K16; widening the lint gate is K17.

---

## 8. Distribution and release

- **Build:** `hatchling` backend with PEP 621 metadata in `pyproject.toml`;
  src-layout (`src/medusa/`); environment and lockfile managed by `uv` (`uv.lock` is
  committed). A single pure-Python universal wheel; Python ≥ 3.13.
- **Branches:** `2.0` is the development line. `main` is the default branch and still
  holds an old 1.x snapshot until 2.0 is merged; 1.x maintenance lives on `1.4`.
- **Release:** semantic versioning; the version lives in `pyproject.toml`.
  `.github/workflows/publish.yml` publishes to PyPI through OIDC trusted publishing
  when a GitHub release is published (the tag must match the version); a manual run
  publishes to TestPyPI (the default) or PyPI. User-visible changes go in `CHANGELOG.md`.
- **Docs:** `docs.yml` deploys the site to `gh-pages` with `mike`: the `dev` version
  on every push to `2.0` or `main`, and the release version plus `latest` on a
  release.
- The one-time release setup (trusted publishers, branch protection, the merge into
  `main`) is TODO.md K22.

---

## 9. License

Apache License 2.0 (permissive, with an explicit patent grant). Contributions are
accepted inbound = outbound under the same license. See `LICENSE` and `NOTICE`.

---

## 10. Known pitfalls

- **Package names shadow modules in `graph/`.** `graph/__init__.py` re-exports
  functions with the same names as their modules, so `medusa.graph.degree` is the
  function, not the module. Inside `graph/`, import from the module:
  `from medusa.graph.degree import degree`.
- **`graph.degree` changed in 2.0.** It returns the standard node strength; 1.x
  returned half of it for symmetric matrices, so numbers ported from 1.x differ
  (`CHANGELOG.md`).
- **Pipelines are stateful.** `fit` continues from the model the pipeline holds. In
  cross-validation, build a new pipeline (or call `restart()`) for every fold.
- **CAR before CSP.** A common average reference makes the CSP covariance
  rank-deficient, so `MICSPLDAPipeline` defaults to `car=False`.
- **Torch leaks.** A module-level `import torch` outside `ml/torch_models/` and the
  torch-gated pipeline modules breaks headless installs. The `headless` CI job
  catches it.
- **Upward imports must stay inside functions.** The ICA and CSP plot methods in
  `signal/` import `plots/`, and `core/legacy/convert.py` imports `pipelines/`. Both
  do it inside the function, which keeps the import order valid; keep it that way.
- **Modal dialogs hang offscreen tests.** A `QMessageBox` waits forever under
  `QT_QPA_PLATFORM=offscreen`; patch it in widget tests.
- **The macOS CI job sometimes gets no runner.** It is cancelled after about 15
  minutes ("not acquired"). That is GitHub capacity, not a test failure: re-run it.
- **Low gates.** The coverage gate is 15 % while real coverage is about 50 %
  (TODO.md K16). `pyproject.toml` ignores `A` / `ANN` outside the blocking layers
  (K17).
- **Names are not uniform yet.** One concept can have several names (`n_cha`,
  `ncha`, `n_channels`) and one name several meanings (`window`); §5.1 covers only
  part of the package (TODO.md K24).

---

## 11. How to work here

- Check the branch and status first: `git status`, `git branch --show-current`.
  Work on `2.0`.
- Set up: `uv sync --extra dev` (add `--extra docs` for the docs). Install PyTorch and
  PyTorch Lightning yourself (https://pytorch.org/get-started/) to run the torch
  tests.
- Run the checks CI runs:
  - `uv run pytest` (one area: `uv run pytest tests/graph`; with coverage:
    `uv run pytest --cov=medusa`).
  - `uv run ruff check --select A,ANN src/medusa/signal src/medusa/graph src/medusa/stimulation_hardware`
    (blocking) and `uv run ruff check .` (advisory).
  - `uv run pytest tests/test_headless_imports.py`.
  - `uv run mkdocs build --strict` (preview: `uv run mkdocs serve`).
- Before you change a public function, search its consumers (`../AGENTS.md` §3) and
  record the change in `CHANGELOG.md`.
- A new pipeline: subclass `DecodingPipeline` (or `TorchPipeline`); implement
  `default_settings`, `fit`, `predict`, `check_consistency`, `to_pickleable_obj` and
  `from_pickleable_obj`; export it in the package `__all__` (lazily if it needs
  torch); add tests that decode synthetic data end to end and round-trip
  `save` / `load`.
- Keep this file, `README.md` and `TODO.md` current when the structure changes.
