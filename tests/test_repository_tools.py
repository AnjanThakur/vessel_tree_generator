"""Protection and portability checks for repository maintenance tools."""

import hashlib
import json
from pathlib import Path
import runpy
import zipfile

import pytest

from tools.package_latex_upload import create_upload


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["01_extract_landmarks.py", "02_landmark_selection.py"])
def test_legacy_gui_scripts_are_inert_on_import(name):
    namespace = runpy.run_path(str(ROOT / "pca_ssm_vessel_tree_generator" / name))
    assert callable(namespace["main"])
    assert "viewer" not in namespace and "np" not in namespace


def manuscript(tmp_path):
    evidence = tmp_path / "evidence"
    source = evidence / "manuscript"
    source.mkdir(parents=True)
    files = {"main.tex": b"\\input{results}\n", "results.tex": b"Saved results\n",
             "supplementary.tex": b"Saved supplement\n", "unused.svg": b"unused"}
    entries = []
    for name, data in files.items():
        (source / name).write_bytes(data)
        entries.append({"relative_path": name, "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)})
    (evidence / "EDITABLE_SOURCE_MANIFEST.json").write_text(json.dumps({"files": entries}))
    return evidence


def test_upload_keeps_active_sources_and_refuses_overwrite(tmp_path):
    evidence = manuscript(tmp_path)
    output = tmp_path / "upload.zip"
    assert create_upload(evidence, output)["status"] == "PASS"
    with zipfile.ZipFile(output) as archive:
        assert "main.tex" in archive.namelist() and "results.tex" in archive.namelist()
        assert "unused.svg" not in archive.namelist()
        assert archive.read("results.tex") == b"Saved results\n"
    with pytest.raises(FileExistsError):
        create_upload(evidence, output)
    with pytest.raises(ValueError, match="outside"):
        create_upload(evidence, evidence / "upload.zip")


def test_upload_rejects_changed_source(tmp_path):
    evidence = manuscript(tmp_path)
    (evidence / "manuscript/results.tex").write_text("changed")
    with pytest.raises(ValueError, match="integrity mismatch"):
        create_upload(evidence, tmp_path / "upload.zip")
    assert not (tmp_path / "upload.zip").exists()
