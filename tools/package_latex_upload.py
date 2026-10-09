"""Create a source-only LaTeX upload ZIP from a verified manuscript package."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import zipfile


INPUT = re.compile(r"\\(?:input|include)\{([^}]+)\}")
GRAPHIC = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")
LOCAL_PACKAGE = re.compile(r"\\(?:documentclass|usepackage|RequirePackage)(?:\[[^\]]*\])?\{([^}]+)\}")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def prepare_upload(evidence_dir: Path) -> dict[str, bytes]:
    """Read only manifest-verified active dependencies; never execute LaTeX."""
    evidence_dir = evidence_dir.resolve()
    source = (evidence_dir / "manuscript").resolve()
    manifest = json.loads((evidence_dir / "EDITABLE_SOURCE_MANIFEST.json").read_text(encoding="utf-8-sig"))
    verified: dict[str, bytes] = {}
    for entry in manifest["files"]:
        relative = entry["relative_path"]
        name = PurePosixPath(relative)
        path = (source / relative).resolve()
        if name.is_absolute() or ".." in name.parts or "\\" in relative or not path.is_relative_to(source):
            raise ValueError(f"Unsafe source-manifest path: {relative}")
        if relative in verified:
            raise ValueError(f"Duplicate source-manifest path: {relative}")
        data = path.read_bytes()
        if len(data) != entry["size_bytes"] or sha256(data) != entry["sha256"]:
            raise ValueError(f"Source integrity mismatch: {relative}")
        verified[relative] = data

    selected: dict[str, bytes] = {}

    def include(relative: str) -> None:
        if relative in selected:
            return
        if relative not in verified:
            raise ValueError(f"Active LaTeX dependency missing from manifest: {relative}")
        selected[relative] = verified[relative]
        if Path(relative).suffix not in {".tex", ".cls", ".sty"}:
            return
        text = re.sub(r"(?<!\\)%.*", "", verified[relative].decode("utf-8-sig"))
        # Current sources resolve inputs relative to the manuscript root.
        for name in INPUT.findall(text):
            include(name if Path(name).suffix else name + ".tex")
        # Class/style definitions also contain unused optional thumbnail macros.
        # Follow actual manuscript figures, not those conditional definitions.
        for name in GRAPHIC.findall(text) if Path(relative).suffix == ".tex" else []:
            candidates = [name, "figures/" + name]
            if not Path(name).suffix:
                candidates += [prefix + name + ext for prefix in ["", "figures/"] for ext in [".pdf", ".png", ".jpg"]]
            found = next((candidate for candidate in candidates if candidate in verified), None)
            if found is None:
                raise ValueError(f"Figure missing from verified source: {name}")
            include(found)
        for names in LOCAL_PACKAGE.findall(text):
            for name in names.split(","):
                for extension in [".cls", ".sty"]:
                    candidate = name.strip() + extension
                    if candidate in verified:
                        include(candidate)

    for name in ["main.tex", "supplementary.tex"]:
        include(name)

    selected["README_UPLOAD.md"] = (
        "# LaTeX upload\n\n"
        "Upload this ZIP as a new LaTeX project. Set main.tex as the main document, "
        "select XeLaTeX in the project compiler settings, then compile. "
        "To compile the supplement, select supplementary.tex "
        "as the main document. A current TeX installation must provide the standard "
        "packages used by the sources; the project-specific CAS class/style is included. "
        "References are supplied in references_ordered.tex; no BibTeX step is needed.\n\n"
        "All active manuscript inputs and used figure PNGs are included. PDFs, build logs, "
        "caches, analysis scripts, unused bibliographies and duplicate SVG/TIFF assets "
        "are omitted. Scientific source bytes match the verified manuscript package.\n\n"
        "Author-input prompts are deliberately retained. Resolve declarations, references "
        "and data/figure permissions before submission. This upload ZIP is an editable "
        "author-review draft, not submission approval or a redistribution licence.\n"
    ).encode("utf-8")
    contents = [
        {"path": name, "size_bytes": len(data), "sha256": sha256(data)}
        for name, data in sorted(selected.items())
    ]
    selected["UPLOAD_MANIFEST.json"] = (json.dumps({
        "source_manifest_sha256": sha256((evidence_dir / "EDITABLE_SOURCE_MANIFEST.json").read_bytes()),
        "main_document": "main.tex",
        "supplement_document": "supplementary.tex",
        "files": contents,
    }, indent=2) + "\n").encode("utf-8")
    return selected


def create_upload(evidence_dir: Path, output: Path) -> dict[str, object]:
    evidence_dir = evidence_dir.resolve()
    output = output.resolve()
    if output.is_relative_to(evidence_dir):
        raise ValueError("Output must be outside the protected manuscript package")
    payload = prepare_upload(evidence_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also prevents a race from replacing an existing ZIP.
    with output.open("xb") as handle, zipfile.ZipFile(handle, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(payload.items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data)
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None or set(archive.namelist()) != set(payload):
            raise ValueError("ZIP readback failed")
        for name, data in payload.items():
            if archive.read(name) != data:
                raise ValueError(f"ZIP payload mismatch: {name}")
    return {"output": str(output), "files": len(payload), "size_bytes": output.stat().st_size,
            "sha256": sha256(output.read_bytes()), "status": "PASS"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="A new ZIP path outside the evidence directory")
    args = parser.parse_args()
    try:
        result = create_upload(args.evidence_dir, args.output)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Upload packaging failed: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
