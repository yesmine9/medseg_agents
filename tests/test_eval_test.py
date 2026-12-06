"""Guards of the one-shot test evaluation (never touches the test images)."""
import json

import pytest

from scripts.eval_test import check_guards, main, write_lock


def test_refuses_without_confirmation(tmp_path):
    with pytest.raises(SystemExit, match="confirm-final"):
        check_guards(confirm=False, force=False, out=tmp_path / "t.json")
    with pytest.raises(SystemExit, match="confirm-final"):
        main([])


def test_refuses_rerun_without_force(tmp_path):
    out = tmp_path / "t.json"; out.write_text("{}")
    with pytest.raises(SystemExit, match="already exists"):
        check_guards(confirm=True, force=False, out=out)
    check_guards(confirm=True, force=True, out=out)          # explicit override is allowed


def test_lock_records_every_run(tmp_path):
    cfg = tmp_path / "c.json"; cfg.write_text("{}")
    ck = tmp_path / "m.pt"; ck.write_bytes(b"w")
    lock = tmp_path / "lock"
    write_lock(str(cfg), str(ck), False, lock)
    write_lock(str(cfg), str(ck), True, lock)
    runs = json.loads(lock.read_text())["runs"]
    assert len(runs) == 2 and runs[1]["forced"] and len(runs[0]["critic_config_md5"]) == 32


def test_collector_refuses_test_split():
    pytest.importorskip("torch")                       # the collector imports the U-Net segmenter
    from scripts.collect_val import collect
    with pytest.raises(SystemExit, match="refuses the test split"):
        collect("test", "unused")
