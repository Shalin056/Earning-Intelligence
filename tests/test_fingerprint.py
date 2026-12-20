"""The app's cache keys must change whenever the model, results or code change."""

from src.inference.fingerprint import code_fingerprint, file_fingerprint


def test_file_fingerprint_follows_content(tmp_path):
    path = tmp_path / "model.joblib"
    assert file_fingerprint(path) == "missing"
    path.write_bytes(b"v1")
    first = file_fingerprint(path)
    path.write_bytes(b"v2")
    assert file_fingerprint(path) != first


def test_code_fingerprint_changes_when_any_python_file_changes(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text("x = 1")
    (tmp_path / "notes.txt").write_text("not code")
    first = code_fingerprint(tmp_path)
    (tmp_path / "notes.txt").write_text("still not code")
    assert code_fingerprint(tmp_path) == first          # only Python files count
    (tmp_path / "pkg" / "a.py").write_text("x = 2")
    assert code_fingerprint(tmp_path) != first
