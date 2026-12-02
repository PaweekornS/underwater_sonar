"""Contact sheet of object patches for visual realism checks: one row per set (real val first), N random
patches per row, canonical orientation (shadow to the right), the same crop as the realism metrics but
upscaled for viewing.

Usage: python tools/patch_sheet.py --domain mine --set naive/s0_p100 --set inpaint/s0_p100 --out sheet.jpg
"""
import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from realism import DATA, real_objects, synth_objects  # noqa: E402
from synth import judge as jd  # noqa: E402

TILE = 112


def row(objects, n, label, rng):
    pick = rng.sample(objects, min(n, len(objects)))
    tiles = [cv2.resize((jd.crop(g, b, sb) * 255).astype(np.uint8), (TILE, TILE), interpolation=cv2.INTER_NEAREST)
             for g, b, _, sb in pick]
    tiles += [np.zeros((TILE, TILE), np.uint8)] * (n - len(tiles))
    strip = cv2.cvtColor(np.hstack(tiles), cv2.COLOR_GRAY2BGR)
    head = np.zeros((TILE, 150, 3), np.uint8)
    for i, part in enumerate(label.split("/")[:2]):
        cv2.putText(head, part, (4, 40 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return np.hstack([head, strip])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=0, help="accepted for scripts/slurm/*.sh; unused")
    args = ap.parse_args()
    rows = [row(real_objects(args.domain, "val"), args.n, "real/val", random.Random(0))]
    for s in args.set:
        rows.append(row(synth_objects(DATA / args.domain / "synth" / s, args.domain), args.n, s, random.Random(0)))
    cv2.imwrite(args.out, np.vstack(rows))
    print("saved", args.out)


if __name__ == "__main__":
    main()
