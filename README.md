# Coronary4D: scaffold-conditioned coronary tree modeling

A research prototype for generating LMCA/LAD/LCX centerlines from frozen statistics, applying radius-only stenosis and prescribed cardiac motion, and exporting NumPy/JSON/VTK artifacts.

[![CI](https://github.com/AnjanThakur/vessel_tree_generator/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AnjanThakur/vessel_tree_generator/actions/workflows/ci.yml)

<img src="submission_release/final_presentation/perspective.png" alt="Example generated LMCA, LAD and LCX centerlines" width="650">

The supported representation has **27 controls / 81 coefficients**, with LMCA5, LAD12 and LCX10. The frozen development model uses **52 selected cases and 13 PCA modes**, retaining **95.55%** of selected-cohort variance. Generation is conditioned on source scaffolds and donors; it is not an unconditional population model. RCA can supply auxiliary preprocessing support, but is not an output branch or part of the 81-D vector.

## Installation

Use a source checkout and an isolated environment. Python 3.11 is the CI configuration; package metadata declares Python >=3.10. Broad dependency ranges are not historical scientific pins. Keep the checkout: the runtime loads frozen statistics from `outputs/lca_ssm/lca_population_model/generator_statistics/`; those data are not embedded in a standalone wheel.

```powershell
git clone https://github.com/AnjanThakur/vessel_tree_generator.git
cd vessel_tree_generator
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m vessel_tree_generator --help
```

On Linux/macOS, use `python3 -m venv .venv` and `.venv/bin/python` for the same commands. Do not change an existing scientific environment to perform manuscript work.

## Generate and inspect a case

Choose a **new external output directory**. The commands below are usage examples; generating artifacts is separate from inspecting the saved evidence.

```powershell
.\.venv\Scripts\python.exe -m vessel_tree_generator generate `
  --output-dir ..\coronary_outputs\focal_lad --preset focal --branch LAD `
  --position 0.45 --length 0.12 --severity 0.65 --seed 20260822
.\.venv\Scripts\python.exe -m vessel_tree_generator verify `
  --input-dir ..\coronary_outputs\focal_lad
.\.venv\Scripts\python.exe -m vessel_tree_generator visualize `
  --input-dir ..\coronary_outputs\focal_lad --standalone-html
```

`--clean` explicitly replaces a selected output directory. Never point it at datasets, frozen statistics, historical evidence or manuscript packages.

```python
from vessel_tree_generator import CoronaryTreeGenerator, GenerationConfig, stenosis_config
from vessel_tree_generator.export import export_case

case = CoronaryTreeGenerator().generate_case(
    stenosis_config("LAD", 0.45, 0.12, 0.65, "focal"),
    generation=GenerationConfig(seed=20260822),
)
export_case(case, "../coronary_outputs/focal_lad")
```

The installed `coronary4d` command is equivalent to `python -m vessel_tree_generator`. [Example lesion configurations](examples/) and [the API guide](SUBMISSION_GUIDE.md) describe additional options.

## Output and visualization

| Artifact | Meaning |
|---|---|
| `geometry_static.npy` | Static branch/point/XYZ-radius array |
| `geometry_cine.npy` | Phase/branch/point/XYZ-radius array |
| `graph.json`, `metadata.json` | Connectivity, parameters and provenance |
| `manifest.json` | File inventory and SHA-256 hashes |
| `vtk/cine.pvd` | ParaView time-series entry point |
| `preview.png` | Geometry/control preview |

Portable outputs use 50 samples per branch by default; the underlying production spline uses 60/180/160 samples. Coordinates and radii are millimetres. Radius taper, lesions, pulsatility, compliance and motion are prescribed controls, not patient-derived predictions.

Open [the representative static tree](submission_release/final_presentation/final_static_tree.vtm) or [cine.pvd](submission_release/final_presentation/cine.pvd) in ParaView and click **Apply**. Curated historical examples remain under `submission_release/final_presentation_52/`; they are recorded artifacts, not independent clinical observations.

## Verified scientific scope

| Saved evaluation | Result and interpretation |
|---|---|
| Development IDs 1-200 | 52 final PCA cases; selection and gates limit generalization |
| Five-fold internal reconstruction | Mean point RMS: Surface 4.840 mm, Cartesian 4.668 mm |
| Frozen held-out IDs 201-400 | 200 attempted; 56 eligible (28%); observed-scaffold conditioning |
| Held-out mean point RMS | Surface 5.511 mm; Cartesian **4.860 mm**, lower mean error |
| Primary Surface local RMS | 3.177 mm; local coefficients are not XYZ displacement |
| Phase 4B numerical generator check | 100 accepted / 119 proposals (84.03%) |
| Matched radius-only control checks | 156 passed; formula controls, not clinical stenosis validation |

These values come from the sealed external analysis packages, not a new run. [Evidence provenance and limitations](docs/PUBLICATION_EVIDENCE.md) distinguish them from earlier repository release reports. Case 299 remains in the primary result. No Surface reconstruction superiority, clinical realism, population representativeness or independent clinical validation is established.

Historical motion closes in position but has a cycle-seam velocity discontinuity. The separately studied C1 candidate changes mean waveform magnitude by 21.46%, lacks physiological calibration and **has not replaced the production law**. Independent anatomical expert review remains pending.

## Tests and repository checks

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
.\.venv\Scripts\python.exe tools\check_python_syntax.py
.\.venv\Scripts\python.exe tools\verify_readme_assets.py
.\.venv\Scripts\python.exe -m pip check
git diff --check
```

The syntax checker compiles every tracked Python file in memory without executing imports or writing bytecode. `tools/run_release_tests.py` also runs the two additional unittest families and dependency checks. It prints the result by default; `--output NEW_EXTERNAL_PATH.json` saves a fresh report without replacing historical evidence.

The current Python 3.14/NumPy/scikit-image environment reproduces the previously documented EllipseModel complex-dtype failure in one legacy ellipse test. This cleanup preserves it rather than changing scientific fitting semantics. The unseen-data work used a separately validated external shim. Do not mistake an old static test-count badge for the status of your environment; read the actual test report.

`tools/verify_final_deliverable.py` performs read-only checks of recorded presentation/export/statistics artifacts. Model-building `pipeline.py` commands can write/refit evidence and are maintenance workflows, not routine verification. Run them only in a deliberately isolated workspace with appropriate authorization.

## LaTeX upload ZIP

The latest prepared manuscript is kept outside this code repository. Build a clean upload ZIP from its verified source manifest:

```powershell
python tools\package_latex_upload.py `
  --evidence-dir ..\vessel_tree_generator_analysis\reports\cbm_submission_preparation_v1 `
  --output ..\vessel_tree_generator_analysis\reports\latex_upload_v1\CBM_latex_upload.zip
```

The builder includes only active TeX/class/style inputs and used figures, preserves source bytes, validates hashes and reads the ZIP back. It refuses to replace an existing ZIP or write inside the sealed evidence package. Upload the ZIP as a new LaTeX project, set `main.tex` as the main document and choose XeLaTeX; choose `supplementary.tex` to build the supplement. Author declarations and submission permissions still require completion. See [the upload guide](docs/LATEX_UPLOAD.md).

## Codebase layout

| Path | Purpose |
|---|---|
| `vessel_tree_generator/` | Supported API/CLI, disease, radius, export, visualization and verification |
| `pca_ssm_vessel_tree_generator/` | Imported/integrated modeling, sampling, motion and extraction modules |
| `outputs/lca_ssm/` | Frozen statistics and selected recorded artifacts |
| `submission_release/` | Historical reports, presentation assets and provenance |
| `tests/`, `tools/` | Regression tests and maintenance/packaging utilities |
| `examples/`, `docs/` | Lesion configurations and project documentation |
| `data/` | Local source data; ignored by Git and excluded from uploads |

The numbered `01_extract_landmarks.py` and `02_landmark_selection.py` are legacy interactive exploration scripts. They now execute only when called directly; importing them does not load data, write files or open a GUI. They are not the validated unseen-cohort processing route. Their optional legacy dependencies are not required for ordinary frozen-statistics generation.

## Provenance, permissions and documentation

- [Architecture](docs/ARCHITECTURE.md) and [historical archive](docs/ARCHIVE.md).
- [Upstream imported-component attribution](pca_ssm_vessel_tree_generator/UPSTREAM.md).
- [Scientific evidence record](docs/PUBLICATION_EVIDENCE.md).
- [LaTeX upload instructions](docs/LATEX_UPLOAD.md).
- [Repository maintenance](docs/MAINTENANCE.md).

No blanket redistribution licence is inferred for source datasets, derived geometries or imported code. Confirm data/figure permissions, imported software licensing and author declarations before public release or submission. Numerical geometry checks and conditional reconstruction do not establish anatomical or clinical validity.
