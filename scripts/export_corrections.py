"""Export the human-corrected masks saved by the demo app as a manifest for FUTURE RETRAINING.

These masks are never used to evaluate the system (they are not ground truth of the benchmark).
Input:  logs/corrections/index.jsonl (+ the mask / image PNG files next to it)
Output: logs/corrections/manifest.json
Usage:  python -m scripts.export_corrections [--root logs/corrections]
"""
import argparse
import json
from pathlib import Path


def build_manifest(root: Path) -> dict:
    idx = root / "index.jsonl"
    recs = [json.loads(line) for line in idx.read_text(encoding="utf-8").splitlines() if line.strip()] \
        if idx.exists() else []
    items = [r for r in recs if (root / r["mask_file"]).exists()]
    return {"purpose": "human-corrected masks for a future retraining round",
            "not_for_evaluation": True, "n_items": len(items),
            "n_with_image": sum(1 for r in items if r.get("image_file")),
            "items": items}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="logs/corrections")
    a = ap.parse_args(argv)
    root = Path(a.root)
    m = build_manifest(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text(json.dumps(m, indent=2))
    print(f"{m['n_items']} corrected masks -> {root / 'manifest.json'}")


if __name__ == "__main__":
    main()
