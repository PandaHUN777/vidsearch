import json
import subprocess
import sys

import numpy as np
import pytest

from vidsearch.core import VidSearch


@pytest.mark.parametrize(
    ("contents", "reason"),
    [
        ('{"encoder":', "invalid JSON in config.json"),
        ("[]", "config.json must contain a JSON object"),
        ('{"encoder": "siglip"}', "missing 'index' in config.json"),
        ('{"encoder": "siglip", "index": "typo"}', "unknown index 'typo'"),
        ('{"encoder": "siglip", "index": []}', "'index' must be a non-empty string"),
        ('{"encoder": "siglip", "index": "numpy", "fps": "fast"}', "'fps' must be a positive number"),
    ],
)
def test_invalid_saved_config(tmp_path, contents, reason):
    (tmp_path / "config.json").write_text(contents, encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        VidSearch.load(str(tmp_path), load_encoder=False)
    assert str(exc.value).startswith(f"Index at {tmp_path} is corrupted or incomplete: ")
    assert reason in str(exc.value)


def test_partial_index_shows_one_line_error_in_cli(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"encoder": "siglip", "index": "numpy"}), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "vidsearch", "info", "--db", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert result.stdout == ""
    assert len(result.stderr.splitlines()) == 1
    assert f"Index at {tmp_path} is corrupted or incomplete:" in result.stderr
    assert "vectors.npy" in result.stderr


def test_invalid_backend_metadata_reports_corruption(tmp_path):
    (tmp_path / "config.json").write_text('{"encoder": "siglip", "index": "numpy"}', encoding="utf-8")
    np.save(tmp_path / "vectors.npy", np.eye(1, dtype="float32"))
    (tmp_path / "metas.json").write_text('{"metas":', encoding="utf-8")
    with pytest.raises(SystemExit, match="invalid index metadata JSON"):
        VidSearch.load(str(tmp_path), load_encoder=False)


def test_metadata_only_load_does_not_require_the_encoder_plugin(tmp_path):
    (tmp_path / "config.json").write_text('{"encoder": "not-installed", "index": "numpy"}', encoding="utf-8")
    np.save(tmp_path / "vectors.npy", np.eye(1, dtype="float32"))
    (tmp_path / "metas.json").write_text('{"metas": []}', encoding="utf-8")
    assert VidSearch.load(str(tmp_path), load_encoder=False).encoder is None
