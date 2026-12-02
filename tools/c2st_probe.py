"""Which simple patch statistic separates real objects from a synthetic set? (phase-1 diagnostic)

The C2ST in scripts/realism.py is a ResNet18 and does not say what it detects. This probe computes
hand-crafted statistics on the same patches (synth/judge.py crops: canonical orientation, 2x box context,
64 x 64) and reports, for each one alone, the AUC of real train vs. the set (folded so 0.5 = no signal and
1.0 = perfect separation in either direction). The statistic with the highest AUC suggests the next lever.

Usage: python tools/c2st_probe.py --domain mine --set inpaint/s0_p100 --set inpaint-speckle/s0_p100
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from realism import DATA, patches, real_objects, synth_objects  # noqa: E402

C = slice(16, 48)  # the box sits in the central half of a judge crop (CONTEXT = 2)


def stats(p):
    """p: 64 x 64 float patch in [0, 1] -> {name: value}."""
    inner = np.zeros_like(p, bool)
    inner[C, C] = True
    lap = cv2.Laplacian(p, cv2.CV_32F)
    mean = cv2.GaussianBlur(p, (0, 0), 1.5)
    ratio = p / np.maximum(mean, 1e-3)
    ok = mean > 0.03
    gx, gy = np.diff(p, axis=1), np.diff(p, axis=0)
    f = np.abs(np.fft.fft2(p - p.mean()))
    ring = np.zeros_like(p, bool)  # 3 px either side of the box edge: a seam shows up as a step here
    ring[13:51, 13:51] = True
    ring[19:45, 19:45] = False
    return {
        "mean": p.mean(),
        "std": p.std(),
        "ctx_mean": p[~inner].mean(),
        "box_mean": p[inner].mean(),
        "box_ctx_ratio": p[inner].mean() / max(p[~inner].mean(), 1e-3),
        "p01": np.percentile(p, 1),
        "p99": np.percentile(p, 99),
        "box_p99": np.percentile(p[inner], 99),
        "box_p01": np.percentile(p[inner], 1),
        "zero_frac": (p < 0.01).mean(),
        "lap_var_ctx": lap[~inner].var(),
        "lap_var_box": lap[inner].var(),
        "speckle_cv_ctx": ratio[~inner & ok].std() if (~inner & ok).sum() > 20 else 0.0,
        "speckle_cv_box": ratio[inner & ok].std() if (inner & ok).sum() > 20 else 0.0,
        "grad_x": np.abs(gx).mean(),
        "grad_y": np.abs(gy).mean(),
        "grad_ring": (np.abs(gx[ring[:, 1:]]).mean() + np.abs(gy[ring[1:, :]]).mean()) / 2,
        "col_banding": p.mean(0).std(),
        "row_banding": p.mean(1).std(),
        "nyquist": (f[32, :].sum() + f[:, 32].sum()) / max(f.sum(), 1e-6),  # checkerboard / grid energy
        "hf_frac": f[16:48, 16:48].sum() / max(f.sum(), 1e-6),  # FFT is unshifted: centre = highest freqs
    }


def auc(a, b):
    """Folded AUC of a scalar: max(AUC, 1 - AUC)."""
    s = (a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean()
    return max(s, 1 - s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--set", action="append", required=True)
    ap.add_argument("--workers", type=int, default=0, help="accepted for scripts/slurm/*.sh; unused")
    args = ap.parse_args()
    real = [stats(p) for p in patches(real_objects(args.domain, "train"))]
    keys = list(real[0])
    R = {k: np.array([s[k] for s in real]) for k in keys}
    out = {}
    for name in args.set:
        fake = [stats(p) for p in patches(synth_objects(DATA / args.domain / "synth" / name, args.domain))]
        F = {k: np.array([s[k] for s in fake]) for k in keys}
        rows = sorted(((auc(R[k], F[k]), k, float(np.median(R[k])), float(np.median(F[k]))) for k in keys), reverse=True)
        out[name] = [{"stat": k, "auc": round(float(a), 3), "real_med": round(r, 4), "set_med": round(f, 4)}
                     for a, k, r, f in rows]
        print(f"\n== {args.domain} {name} (real {len(real)}, set {len(fake)})")
        for a, k, r, f in rows[:8]:
            print(f"  {k:16s} AUC {a:.3f}   real {r:.4f}  set {f:.4f}")
    dst = REPO / "results" / "realism" / f"{args.domain}__probe.json"
    prev = json.loads(dst.read_text()) if dst.exists() else {}
    dst.write_text(json.dumps({**prev, **out}, indent=1))


if __name__ == "__main__":
    main()
