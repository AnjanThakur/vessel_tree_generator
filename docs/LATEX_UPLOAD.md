# LaTeX upload

Use the verified `cbm_submission_preparation_v1` source package in the external
analysis reports directory. The earlier manuscript and its hash manifest remain
sealed. The repository contains the packaging tool, not patient data or a copy
of the manuscript evidence.

```powershell
python tools\package_latex_upload.py `
  --evidence-dir ..\vessel_tree_generator_analysis\reports\cbm_submission_preparation_v1 `
  --output ..\vessel_tree_generator_analysis\reports\latex_upload_v1\CBM_latex_upload.zip
```

Upload the ZIP as a **new project** in your LaTeX editor. `main.tex` is at the
ZIP root. Set the compiler to **XeLaTeX**, then compile. For the supplementary
PDF, change the main document to `supplementary.tex` and compile again.
The local verification uses the existing Tectonic/XeTeX toolchain; remote
upload or compilation is not performed by the packaging script.

The archive contains all active manuscript inputs, local CAS class/style files,
and the 20 used figure PNGs. References are supplied through
`references_ordered.tex`; no BibTeX run is required. The editor's TeX
installation must supply standard packages such as `stix` and `hyperref`.
Compiled PDFs, caches, logs, unused bibliographies, analysis scripts and
duplicate SVG/TIFF figures are excluded. The publication asset package retains
the vector and TIFF versions separately.

`UPLOAD_MANIFEST.json` gives the SHA-256 hash of each included source file and
the original source-manifest hash. The builder rejects changed/missing source
files, unsafe paths, an existing output ZIP, and output paths inside the sealed
input package. It reads every ZIP member back before reporting success.

The upload is an editable author-review draft. Author-input prompts are retained;
declarations, ethics/data/figure permissions and the reference exceptions must
be resolved before submission. Creating or uploading a ZIP does not authorize
journal submission or public redistribution.
