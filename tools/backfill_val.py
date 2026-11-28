"""Add val metrics to results/*.json written before train.py evaluated on val. Re-evaluates each run's saved
best.pt (selected on val during training) on the real val split, with the run's own data yaml.

Usage: python tools/backfill_val.py [--real 1.0] [--model yolon]
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from train import NAMES, RUNS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", type=float)
    ap.add_argument("--model", default="yolon")
    args = ap.parse_args()
    from ultralytics import YOLO

    for p in sorted((REPO / "results").glob("*.json")):
        r = json.loads(p.read_text())
        if "val" in r or r["model"] != args.model or (args.real is not None and r["real"] != args.real):
            continue
        run_dir = RUNS / r["run_id"]
        best, data = run_dir / "train" / "weights" / "best.pt", run_dir / "data_train.yaml"
        if not (best.exists() and data.exists()):
            print(f"skip {r['run_id']}: missing weights or data yaml")
            continue
        box = YOLO(str(best)).val(data=str(data), split="val", imgsz=r["imgsz"], batch=r["batch"],
                                  project=str(run_dir), name="val", exist_ok=True, plots=False, verbose=False).box
        names = NAMES[r["domain"]]
        r["val"] = {"map50_95": box.map, "map50": box.map50, "precision": box.mp, "recall": box.mr,
                    "per_class": {names[c]: {"map50_95": float(box.maps[c])} for c in range(len(names))}}
        p.write_text(json.dumps(r, indent=2) + "\n")
        print(r["run_id"], f"val map50 {box.map50:.3f}", flush=True)


if __name__ == "__main__":
    main()
