"""Apply a post-processing step to the generated objects of an existing synthetic set, writing a new set
(<method>-<step>/<same subdir>) for the realism metrics. Phase 1 uses this to test realism levers without
re-running the generators.

Steps: speckle (synth/speckle.py), level (synth/level.py), level-speckle (level, then speckle),
speckle-tone (speckle, then synth/tone.py against the domain's real train objects),
speckle-hl (speckle, then tone.highlight: per-object highlight stretch to the real median p99).

Usage: python tools/postprocess_set.py --domain mine --set inpaint/s0_p100 --step speckle
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from realism import DATA, generated_boxes, real_objects  # noqa: E402
from synth import inpaint as ip  # noqa: E402
from synth import level, speckle, tone  # noqa: E402
from synth.geometry import analyze  # noqa: E402


def alpha_map(shape, box, win, starboard):
    """The feathered blend weight that ip.uncrop used for this box, cropped to the window."""
    canvas = np.zeros(shape, np.uint8)
    ip.uncrop(canvas, np.full((ip.RES, ip.RES), 255.0), ip.mask_in_window(box, win, starboard), win, starboard)
    wx, wy, side = win
    return canvas[wy:wy + side, wx:wx + side].astype(np.float32) / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--set", required=True, help="e.g. inpaint/s0_p100")
    ap.add_argument("--step", default="speckle", choices=["speckle", "level", "level-speckle", "speckle-tone", "speckle-hl"])
    ap.add_argument("--workers", type=int, default=0, help="accepted for scripts/slurm/*.sh; unused")
    args = ap.parse_args()
    method, sub = args.set.split("/")
    src = DATA / args.domain / "synth" / method / sub
    dst = DATA / args.domain / "synth" / f"{method}-{args.step}" / sub
    for d in ("images", "labels", "generated"):
        (dst / d).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    cvs, gains, tones = [], [], []
    ref = (tone.reference([(g, b) for g, b, _, _ in real_objects(args.domain, "train")], ip.window)
           if args.step.endswith("tone") else None)
    hl = (tone.reference_p99([(g, b) for g, b, _, _ in real_objects(args.domain, "train")], ip.window)
          if args.step.endswith("hl") else None)
    for name, boxes in generated_boxes(src, args.domain).items():
        g = cv2.imread(str(src / "images" / name), cv2.IMREAD_GRAYSCALE)
        h, w = g.shape
        sw = analyze(g)
        for _, x0, y0, x1, y1 in boxes:
            b = (x0, y0, x1, y1)
            win = ip.window(b, w, h)
            a = alpha_map(g.shape, b, win, sw.side((x0 + x1) / 2) > 0)
            if args.step.startswith("level"):
                k = level.match(g, a, win, b)
                if k is not None:
                    gains.append(k)
            if "speckle" in args.step:
                t, c = speckle.restore(g, a, win, rng)
                if t is not None:
                    cvs.append((t, c))
            if ref is not None:
                k = tone.match(g, a, win, b, ref)
                if k is not None:
                    tones.append(k)
            if hl is not None:
                k = tone.highlight(g, a, win, b, hl)
                if k is not None:
                    tones.append(k)
        cv2.imwrite(str(dst / "images" / name), g)
        shutil.copy(src / "labels" / name.replace(".png", ".txt"), dst / "labels")
        (dst / "generated" / name.replace(".png", ".txt")).write_text(
            "".join(f"{c} {x0} {y0} {x1} {y1}\n" for c, x0, y0, x1, y1 in boxes))
    t, c = np.array(cvs).T if cvs else (np.zeros(1), np.zeros(1))
    stats = {"source": args.set, "step": args.step, "objects": len(cvs),
             "tone_median": np.median(tones, axis=0).tolist() if tones else None, "hl_target_p99": hl,
             "level_gain_median": float(np.median(gains)) if gains else None,
             "level_gain_iqr": [float(q) for q in np.percentile(gains, [25, 75])] if gains else None,
             "seabed_cv_mean": float(t.mean()), "generated_cv_mean_before": float(c.mean())}
    (dst / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
