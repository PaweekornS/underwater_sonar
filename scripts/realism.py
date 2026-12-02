"""Realism metrics of synthetic objects (plan in docs/experiments.md), per domain.

Distribution metrics, synthetic object patches vs. real val object patches:
  FID and KID (Inception-v3 pool3, the pytorch-fid weights), CMMD (CLIP ViT-L/14-336, Gaussian-kernel MMD,
  Jayasumana et al. CVPR 2024), Precision / Recall / Density / Coverage (Naeem et al. ICML 2020, k=5,
  Inception features). With 69-156 val objects per domain FID is biased upwards; KID is the main metric.
Reconstruction metrics (--recon diffusion|gan): each real val object is masked and redrawn by the generator,
  then compared with the original inside its box: SSIM, PSNR (on [0, 255] gray) and LPIPS (AlexNet).

Patches are judge crops (synth/judge.py: canonical orientation, 2x box context). Real train objects give
the floor for the distribution metrics (set name `real-train`).

Usage:
  python scripts/realism.py --domain mine --set real-train --set inpaint/s0_p100 --set naive/s0_p100
  python scripts/realism.py --domain mine --recon diffusion --gen-tag all_s0_p100
Output: results/realism/<domain>__<set>.json
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from synth import judge as jd  # noqa: E402
from synth.bank import read_boxes  # noqa: E402
from synth.geometry import analyze  # noqa: E402

SCRATCH = Path("/scratch/lt200304-dipmt/paweekorn")
DATA = SCRATCH / "data"
os.environ.setdefault("HF_HOME", str(SCRATCH / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
CLIP = "openai/clip-vit-large-patch14-336"


# ---------------------------------------------------------------- objects
def real_objects(domain, split):
    """(gray, box, class, starboard) for every labelled object of a real split."""
    out = []
    for f in (REPO / "data" / "splits" / domain / f"{split}.txt").read_text().split():
        g = cv2.imread(str(DATA / domain / "images" / f), cv2.IMREAD_GRAYSCALE)
        h, w = g.shape
        sw = analyze(g)
        for c, x0, y0, x1, y1 in read_boxes(DATA / domain / "labels" / f"{Path(f).stem}.txt", w, h):
            b = (max(0, x0), max(0, y0), min(w, x1), min(h, y1))
            if b[2] - b[0] >= 3 and b[3] - b[1] >= 3:
                out.append((g, b, c, sw.side((b[0] + b[2]) / 2) > 0))
    return out


def generated_boxes(set_dir, domain):
    """{image name: [(c, x0, y0, x1, y1)]} of the synthetic objects of a set.
    gen_inpaint.py sets: read generated/ if present; older sets replay gen_inpaint.py's background choice and
    take the labels after the background's own. Other sets (make_synth.py): every label of an image that is
    not in the real background is synthetic; make_synth.py writes added/ for this."""
    set_dir = Path(set_dir)
    for sub in ("generated", "added"):
        if (set_dir / sub).is_dir():
            return {p.stem + ".png": [tuple(map(int, l.split())) for l in p.read_text().splitlines() if l.strip()]
                    for p in sorted((set_dir / sub).glob("*.txt"))}
    seed, pct = (int(t[1:]) for t in set_dir.name.split("_"))  # s{seed}_p{pct}; both generators draw
    split = REPO / "data" / "splits" / domain / ("train.txt" if pct == 100 else f"train_s{seed}_p{pct}.txt")
    real = split.read_text().split()  # the background with Random(seed * 1_000_003 + i).randrange first
    out = {}
    for lab in sorted((set_dir / "labels").glob("syn_*.txt")):
        i = int(lab.stem.split("_")[1])
        bg = real[random.Random(seed * 1_000_003 + i).randrange(len(real))]
        img = cv2.imread(str(set_dir / "images" / f"{lab.stem}.png"), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape
        n_bg = len(read_boxes(DATA / domain / "labels" / f"{Path(bg).stem}.txt", w, h))
        out[f"{lab.stem}.png"] = read_boxes(lab, w, h)[n_bg:]
    return out


def synth_objects(set_dir, domain):
    out = []
    for name, boxes in generated_boxes(set_dir, domain).items():
        if not boxes:
            continue
        g = cv2.imread(str(Path(set_dir) / "images" / name), cv2.IMREAD_GRAYSCALE)
        sw = analyze(g)
        out += [(g, tuple(b[1:]), b[0], sw.side((b[1] + b[3]) / 2) > 0) for b in boxes]
    return out


def patches(objects):
    return np.stack([jd.crop(g, b, sb) for g, b, _, sb in objects])  # N x 64 x 64 in [0, 1]


# ---------------------------------------------------------------- features
class Features:
    def __init__(self, device):
        from pytorch_fid.inception import InceptionV3
        from transformers import CLIPModel
        self.device = device
        self.inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).eval().to(device)
        self.clip = CLIPModel.from_pretrained(CLIP).eval().to(device)
        self.clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device)[None, :, None, None]
        self.clip_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device)[None, :, None, None]

    @torch.no_grad()
    def __call__(self, p):
        """p: N x H x W in [0, 1] -> (inception N x 2048, clip N x 768, L2-normalised)."""
        inc, clp = [], []
        for i in range(0, len(p), 128):
            x = torch.tensor(p[i:i + 128], device=self.device)[:, None].repeat(1, 3, 1, 1)
            inc.append(self.inception(x)[0][:, :, 0, 0].cpu())  # resizes to 299 and normalises itself
            xc = (F.interpolate(x, size=336, mode="bicubic", align_corners=False).clamp(0, 1) - self.clip_mean) / self.clip_std
            e = self.clip.get_image_features(pixel_values=xc)
            e = e if torch.is_tensor(e) else e.pooler_output
            clp.append(F.normalize(e, dim=-1).cpu())
        return torch.cat(inc).double().numpy(), torch.cat(clp).double().numpy()


# ---------------------------------------------------------------- metrics
def fid(a, b):
    """Frechet distance between Gaussians fitted to the features (Heusel et al. 2017)."""
    from scipy import linalg
    m1, m2, s1, s2 = a.mean(0), b.mean(0), np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)
    if not np.isfinite(covmean).all():  # near-singular product (few samples, 2048 dims): regularise
        eps = 1e-6 * np.eye(len(s1))
        covmean = linalg.sqrtm((s1 + eps) @ (s2 + eps))
    return float(((m1 - m2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean.real))


def kid(a, b, subsets=100, size=100, seed=0):
    """Unbiased MMD^2 with kernel (x.y / d + 1)^3 (Binkowski et al. 2018), mean and std over subsets."""
    rng = np.random.default_rng(seed)
    d, n = a.shape[1], min(size, len(a), len(b))
    vals = []
    for _ in range(subsets):
        x, y = a[rng.choice(len(a), n, replace=False)], b[rng.choice(len(b), n, replace=False)]
        kxx, kyy, kxy = (x @ x.T / d + 1) ** 3, (y @ y.T / d + 1) ** 3, (x @ y.T / d + 1) ** 3
        vals.append((kxx.sum() - np.trace(kxx) + kyy.sum() - np.trace(kyy)) / (n * (n - 1)) - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))


def cmmd(a, b, sigma=10.0, scale=1000.0):
    """MMD^2 with a Gaussian kernel on CLIP embeddings, as in the CMMD reference code (x1000)."""
    g = 1 / (2 * sigma ** 2)
    sq = lambda x, y: (x * x).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2 * x @ y.T  # noqa: E731
    kxx, kyy, kxy = np.exp(-g * sq(a, a)), np.exp(-g * sq(b, b)), np.exp(-g * sq(a, b))
    n, m = len(a), len(b)
    return float(scale * ((kxx.sum() - n) / (n * (n - 1)) + (kyy.sum() - m) / (m * (m - 1)) - 2 * kxy.mean()))


def prdc(real, fake, k=5):
    """Precision, recall, density, coverage (Naeem et al. 2020)."""
    dist = lambda x, y: np.sqrt(np.maximum((x * x).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2 * x @ y.T, 0))  # noqa: E731
    rr, ff, rf = dist(real, real), dist(fake, fake), dist(real, fake)
    r_rad = np.sort(rr, 1)[:, k]  # k-th neighbour, index 0 is the point itself
    f_rad = np.sort(ff, 1)[:, k]
    return {"precision": float((rf < r_rad[:, None]).any(0).mean()),
            "recall": float((rf < f_rad[None, :]).any(1).mean()),
            "density": float((rf < r_rad[:, None]).sum(0).mean() / k),
            "coverage": float((rf.min(1) < r_rad).mean())}


def distribution(feat, ref, objects):
    inc_r, clip_r = ref
    inc_f, clip_f = feat(patches(objects))
    k, ks = kid(inc_r, inc_f)
    return {"n_objects": len(objects), "fid": fid(inc_r, inc_f), "kid": k, "kid_std": ks,
            "cmmd": cmmd(clip_r, clip_f), **prdc(inc_r, inc_f)}


def c2st(real, fake, device, epochs=10, seed=0):
    """Classifier two-sample test (Lopez-Paz & Oquab 2017), a development metric: a ResNet18 learns real vs.
    synthetic patches on a 70% split (balanced by subsampling), and its AUC on the other 30% is returned.
    0.5 means indistinguishable; 1.0 means trivially separable."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    n = min(len(real), len(fake))
    a, b = real[rng.permutation(len(real))[:n]], fake[rng.permutation(len(fake))[:n]]
    k = int(0.7 * n)
    xtr = jd.to_tensor(list(a[:k]) + list(b[:k]))
    ytr = torch.tensor([1.0] * k + [0.0] * k)
    xte = jd.to_tensor(list(a[k:]) + list(b[k:]))
    yte = np.array([1] * (n - k) + [0] * (n - k))
    model = jd.build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            x = xtr[idx].flip(2) if torch.rand(1) < 0.5 else xtr[idx]
            loss = F.binary_cross_entropy_with_logits(model(x.to(device))[:, 0], ytr[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        s = torch.cat([torch.sigmoid(model(xte[i:i + 256].to(device)))[:, 0].cpu() for i in range(0, len(xte), 256)]).numpy()
    pos, neg = s[yte == 1], s[yte == 0]
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def reconstruction(domain, model, tag, ckpt, device):
    """Mask each real val object, redraw it, and compare inside the box (SSIM, PSNR, LPIPS)."""
    import lpips
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    from synth.generators import Inpainter
    gen = Inpainter(model, tag, ckpt, seed=0, device=device)
    lp = lpips.LPIPS(net="alex", verbose=False).to(device)
    ssim, psnr, dist = [], [], []
    for g, b, c, sb in real_objects(domain, "val"):
        fake = g.copy()
        gen.inpaint(fake, b, domain, c, sb)
        x0, y0, x1, y1 = b
        r, f = g[y0:y1, x0:x1], fake[y0:y1, x0:x1]
        ssim.append(structural_similarity(r, f, data_range=255, win_size=min(7, (min(r.shape) // 2) * 2 + 1)))
        psnr.append(peak_signal_noise_ratio(r, f, data_range=255))
        t = lambda a: torch.tensor(cv2.resize(a, (64, 64)) / 127.5 - 1, dtype=torch.float32, device=device)[None, None].repeat(1, 3, 1, 1)  # noqa: E731
        with torch.no_grad():
            dist.append(float(lp(t(r), t(f))))
    return {"n_objects": len(ssim), "ssim": float(np.mean(ssim)), "psnr": float(np.mean(psnr)),
            "lpips": float(np.mean(dist)), "generator": f"{model}:{tag}/{ckpt}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--set", action="append", default=[],
                    help="synth folder relative to data/<domain>/synth (e.g. inpaint/s0_p100), or real-train")
    ap.add_argument("--recon", choices=["diffusion", "gan"], help="reconstruction metrics of this generator")
    ap.add_argument("--gen-tag", default="all_s0_p100")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--c2st", action="store_true",
                    help="also run the real-vs-synthetic classifier test (development metric, not reported)")
    ap.add_argument("--workers", type=int, default=0, help="accepted for scripts/slurm/*.sh; unused")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = REPO / "results" / "realism"
    out.mkdir(parents=True, exist_ok=True)

    if args.set:
        feat = Features(dev)
        val_objs = real_objects(args.domain, "val")
        ref = feat(patches(val_objs))
        real_train = patches(real_objects(args.domain, "train")) if args.c2st else None
        for s in args.set:
            objs = real_objects(args.domain, "train") if s == "real-train" else synth_objects(DATA / args.domain / "synth" / s, args.domain)
            r = {"domain": args.domain, "set": s, "n_ref": len(ref[0]), **distribution(feat, ref, objs)}
            if args.c2st:  # real train vs. the set; for real-train itself, real train vs. real val (the 0.5 floor)
                r["c2st_auc"] = c2st(real_train, patches(val_objs if s == "real-train" else objs), dev)
            (out / f"{args.domain}__{s.replace('/', '__')}.json").write_text(json.dumps(r, indent=2) + "\n")
            print(json.dumps(r), flush=True)
    if args.recon:
        r = {"domain": args.domain, **reconstruction(args.domain, args.recon, args.gen_tag, args.ckpt, dev)}
        name = f"{args.domain}__recon__{args.recon}__{args.gen_tag}{('__' + args.ckpt) if args.ckpt else ''}"
        (out / f"{name}.json").write_text(json.dumps(r, indent=2) + "\n")
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
