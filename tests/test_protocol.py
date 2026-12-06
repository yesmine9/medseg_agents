"""Integrity: the frozen v1 results must never change (docs/protocol.md)."""
import hashlib
import json
from pathlib import Path

V1 = Path("results/v1")


def test_v1_results_unchanged():
    manifest = json.loads((V1 / "MANIFEST.json").read_text())
    assert len(manifest) >= 9
    for name, digest in manifest.items():
        assert hashlib.md5((V1 / name).read_bytes()).hexdigest() == digest, f"{name} was modified"


def test_freeze_refuses_overwrite():
    import pytest
    from scripts.freeze_v1 import main
    with pytest.raises(SystemExit, match="never overwritten"):
        main()
