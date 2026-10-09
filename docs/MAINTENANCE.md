# Repository maintenance

## Boundaries

- Keep local datasets under ignored `data/`; do not stage archives or volumes.
- Preserve frozen statistics, recorded outputs, historical reports and external
  scientific/manuscript evidence. A code cleanup does not authorize rerunning
  model fitting, changing thresholds or replacing the motion implementation.
- Write new exports/reports to new external directories. Avoid examples that
  run `--clean` against `submission_release/` or canonical model outputs.
- The imported component's provenance is in
  `pca_ssm_vessel_tree_generator/UPSTREAM.md`; no new licence is inferred.

## Checks

```powershell
python -B tools\check_python_syntax.py
python -B tools\verify_readme_assets.py
python -B -m pytest -q -p no:cacheprovider
python -B -m pip check
git diff --check
```

`check_python_syntax.py` compiles every tracked Python source in memory, without
importing modules or creating `__pycache__`. It also includes new tools/tests
before staging. CI runs this check instead of writing compilation artifacts.
Temporary test outputs must be writable in the selected execution environment.

`tools/run_release_tests.py` runs pytest, the two additional unittest families,
syntax checks and `pip check`. Its default output is stdout. Use
`--output NEW_EXTERNAL_REPORT.json` for a fresh machine-readable result; existing
reports are never overwritten. Tests use temporary outputs rather than altering
the recorded scientific cohorts.

The Python 3.14/NumPy/scikit-image environment has a documented complex-dtype
compatibility failure in the legacy ellipse test. Record the failure honestly.
The external unseen-extraction shim was scientifically validated separately;
do not silently add it to production or change packages just to make cleanup
checks green. No tests are skipped or weakened by this cleanup.

## Legacy interactive scripts

`01_extract_landmarks.py` and `02_landmark_selection.py` now have `main()` guards.
Imports do not load volumes, save artifacts, install packages or open Napari.
Direct execution retains the historical code and interactive behavior; optional
legacy dependencies are still required for that route. Use the validated current
LCA extraction route for authorized unseen-data work, not these scripts.

## Commit discipline

Review `git diff --stat`, `git diff --check` and explicit staged paths. Keep
datasets, generated ZIPs and environment directories out of commits. Commit
source/docs/tests together with the checks and any known failures recorded in
the commit message. Do not push or publish without authorization.
