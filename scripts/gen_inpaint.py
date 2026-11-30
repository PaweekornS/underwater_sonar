"""Generate synthetic images by box-conditioned inpainting, with verification.

For each synthetic image: take a real background from the subset, choose boxes (class, size and count
from the subset's distribution; positions on seafloor, not overlapping), inpaint an object into each box
with the domain's LoRA, then verify every new object:
  - judge (default): the object-vs-seabed classifier of synth/judge.py, trained on the same real subset
    and calibrated on unseen val objects (threshold at 90% val recall), must accept the box; or
  - detector (--verify detector, older): S/N >= MIN_SNR and a YOLO11n trained on the same subset finds
    it with IoU >= 0.5.
Failed objects are restored to the original pixels and regenerated, up to MAX_TRIES; still-failing ones
are dropped. The acceptance rate is written to stats.json.

Output: DATA/<domain>/synth/inpaint[-gan][-noverify]/s{seed}_p{pct}/{images,labels,stats.json}

Example: python scripts/gen_inpaint.py --domain aquascan --seed 0 --real 0.25 --count-ratio 1
"""
import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from synth import inpaint as ip  # noqa: E402
from synth.bank import read_boxes  # noqa: E402
from synth.geometry import analyze  # noqa: E402
from synth.paths import ARTIFACTS  # noqa: E402

SCRATCH = Path("/scratch/lt200304-dipmt/paweekorn")
DATA = SCRATCH / "data"
os.environ.setdefault("HF_HOME", str(SCRATCH / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
NAMES = {"cylinder2": ["cylinder", "manta"], "mine": ["MILCO", "NOMBO"], "aquascan": ["human"]}
MIN_SNR = 1.0
MAX_TRIES = 3


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=list(NAMES))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--real", type=float, required=True)
    ap.add_argument("--count-ratio", type=float, default=1.0)
    ap.add_argument("--model", default="diffusion", choices=["diffusion", "gan"],
                    help="diffusion: SD1.5-inpainting LoRA; gan: pix2pix generator from train_gan_inpaint.py")
    ap.add_argument("--generator", default="all", choices=["all", "domain"],
                    help="all: the pooled generator (one per type, full train splits of every domain); "
                         "domain: a per-domain generator trained on this (seed, real %%) subset")
    ap.add_argument("--no-verify", action="store_true", help="ablation: keep every generated object")
    ap.add_argument("--verify", default="judge", choices=["judge", "detector"])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--guidance", type=float, default=4.0)
    ap.add_argument("--judge-recall", type=float, default=0.9, choices=[0.5, 0.7, 0.8, 0.9],
                    help="judge threshold that accepts this fraction of real val objects; lower is stricter")
    ap.add_argument("--realism-filter", action="store_true",
                    help="also reject objects the real-vs-generated judge (train_realism_judge.py) finds fake")
    ap.add_argument("--margin", type=int, default=0,
                    help="px kept between a new box and any non-seafloor pixel (nadir, water column, edges)")
    ap.add_argument("--gen-tag", default="", help="generator folder variant, e.g. all_s0_p100_v2r16")
    ap.add_argument("--ckpt", default="", help="generator checkpoint, e.g. step6000 (default: final)")
    ap.add_argument("--name", default="", help="suffix of the output synth folder, for variants")
    ap.add_argument("--workers", type=int, default=0, help="accepted for scripts/slurm/array.sh; unused")
    args = ap.parse_args()

    from ultralytics import YOLO

    pct = round(args.real * 100)
    split = REPO / "data" / "splits" / args.domain / ("train.txt" if pct == 100 else f"train_s{args.seed}_p{pct}.txt")
    real = [DATA / args.domain / "images" / f for f in split.read_text().split()]
    name = (("inpaint" if args.model == "diffusion" else "inpaint-gan")
            + ("-noverify" if args.no_verify else "" if args.verify == "judge" else "-det")
            + (f"-{args.name}" if args.name else ""))
    out = DATA / args.domain / "synth" / name / f"s{args.seed}_p{pct}"
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    (out / "generated").mkdir(parents=True, exist_ok=True)

    # Subset statistics: objects per positive image, class frequencies, box sizes per (class, image size).
    counts, classes, sizes = [], [], {}
    for im in real:
        h, w = cv2.imread(str(im), cv2.IMREAD_GRAYSCALE).shape
        boxes = read_boxes(DATA / args.domain / "labels" / f"{im.stem}.txt", w, h)
        if boxes:
            counts.append(len(boxes))
        for c, x0, y0, x1, y1 in boxes:
            classes.append(c)
            sizes.setdefault((c, f"{w}x{h}"), []).append((x1 - x0, y1 - y0))

    tag = args.gen_tag or ("all_s0_p100" if args.generator == "all" else f"{args.domain}_s{args.seed}_p{pct}")
    from synth.generators import Inpainter
    gen = Inpainter(args.model, tag, args.ckpt, args.steps, args.guidance, args.seed)
    detector = judge = realism = None
    if not args.no_verify and args.verify == "judge":
        from synth.judge import Judge
        judge = Judge(ARTIFACTS / "judge" / f"{args.domain}_s0_p100", device="cuda")  # per-domain judge, full train split
        judge_thr = judge.meta["thresholds"][f"{args.judge_recall:g}"]
        if args.realism_filter:
            realism = Judge(ARTIFACTS / "realism_judge" / args.domain, device="cuda")
    elif not args.no_verify:
        run = f"{args.domain}_r{pct}_none_augon_yolon_s{args.seed}"
        detector = YOLO(str(SCRATCH / "runs" / run / "train" / "weights" / "best.pt"))

    def inpaint(gray, box, c, starboard):
        return gen.inpaint(gray, box, args.domain, c, starboard)

    n = math.ceil(len(real) * args.count_ratio)
    tried = accepted = 0
    for i in range(n):
        rng = random.Random(args.seed * 1_000_003 + i)
        bg = real[rng.randrange(len(real))]
        gray = cv2.imread(str(bg), cv2.IMREAD_GRAYSCALE)
        original = gray.copy()
        h, w = gray.shape
        ui = cv2.imread(str(DATA / args.domain / "uimask" / bg.name), cv2.IMREAD_GRAYSCALE) if args.domain == "aquascan" else None
        swath = analyze(gray, None if ui is None else ui > 0)
        floor = swath.seafloor
        if args.margin:  # erode: keep boxes away from nadir, the water column, UI and the swath edges
            k = 2 * args.margin + 1
            floor = cv2.erode(floor.astype(np.uint8), np.ones((k, k), np.uint8), borderValue=0) > 0
        existing = read_boxes(DATA / args.domain / "labels" / f"{bg.stem}.txt", w, h)
        occupied = np.zeros((h, w), bool)
        for _, x0, y0, x1, y1 in existing:
            occupied[max(0, y0 - 8):y1 + 8, max(0, x0 - 8):x1 + 8] = True

        # choose boxes: class from subset frequency, size from same class and image-size group, on seafloor
        pending = []
        for _ in range(counts[rng.randrange(len(counts))] if counts else 1):
            c = classes[rng.randrange(len(classes))]
            pool = sizes.get((c, f"{w}x{h}")) or [s for (cc, _), v in sizes.items() if cc == c for s in v]
            bw, bh = pool[rng.randrange(len(pool))]
            ys, xs = np.nonzero(floor[: h - bh, : w - bw])
            for _ in range(100):
                if not len(xs):
                    break
                j = rng.randrange(len(xs))
                x, y = int(xs[j]), int(ys[j])
                # keep the whole inpainting window clear of other objects, so they are never redrawn
                wx, wy, side = ip.window((x, y, x + bw, y + bh), w, h)
                if floor[y:y + bh, x:x + bw].all() and not occupied[wy:wy + side, wx:wx + side].any():
                    occupied[wy:wy + side, wx:wx + side] = True
                    pending.append(((x, y, x + bw, y + bh), c, swath.side(x + bw / 2) > 0))
                    break

        new = []
        for attempt in range(1 if args.no_verify else MAX_TRIES):
            if not pending:
                break
            wins = [inpaint(gray, box, c, sb) for box, c, sb in pending]
            tried += len(pending)
            if args.no_verify:
                new += [(c, *box) for box, c, _ in pending]
                accepted += len(pending)
                break
            preds = [] if judge else detector.predict(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), imgsz=1024, conf=0.05,
                                     verbose=False)[0].boxes.xyxy.cpu().numpy()
            still = []
            for (box, c, sb), (wx, wy, side) in zip(pending, wins):
                if judge:
                    ok = judge.prob(gray, box, sb) >= judge_thr and (realism is None or realism.accept(gray, box, sb))
                else:
                    ok = ip.signal_to_noise(gray, box) >= MIN_SNR and any(iou(box, p) >= 0.5 for p in preds)
                if ok:
                    new.append((c, *box))
                    accepted += 1
                else:  # undo this window and try again
                    gray[wy:wy + side, wx:wx + side] = original[wy:wy + side, wx:wx + side]
                    still.append((box, c, sb))
            pending = still

        cv2.imwrite(str(out / "images" / f"syn_{i:05d}.png"), gray)
        lines = [f"{c} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}\n"
                 for c, x0, y0, x1, y1 in existing + new]
        (out / "labels" / f"syn_{i:05d}.txt").write_text("".join(lines))
        # which boxes were generated (pixels, xyxy): realism metrics and the realism judge need them
        (out / "generated" / f"syn_{i:05d}.txt").write_text(
            "".join(f"{c} {x0} {y0} {x1} {y1}\n" for c, x0, y0, x1, y1 in new))
        if i % 50 == 0:
            print(f"{i}/{n} attempts {tried} accepted {accepted}", flush=True)

    stats = {"images": n, "judge_threshold": judge_thr if judge else None, "inpaint_attempts": tried, "accepted": accepted,
             "acceptance_rate": accepted / max(tried, 1), **vars(args)}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
