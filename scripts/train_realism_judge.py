"""Train the real-vs-generated judge used by gen_inpaint.py --realism-filter.

A ResNet18 (synth/judge.py) learns to tell real objects (label 1) from generated ones (label 0), per domain.
Training: real train objects vs. generated objects of seed 0 sets. Calibration: real val objects vs.
generated objects of seed 1 sets (unseen backgrounds). The threshold keeps KEEP_REAL of real val objects, so
only objects that look clearly less real than a typical real one are rejected.

Output: /scratch/.../realism_judge/<domain>/{judge.pt, meta.json}, loadable with synth.judge.Judge.

Example: python scripts/train_realism_judge.py --domain mine --sets inpaint inpaint-gan
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from realism import DATA, real_objects, synth_objects  # noqa: E402
from synth import judge as jd  # noqa: E402
from synth.paths import ARTIFACTS  # noqa: E402

KEEP_REAL = 0.5


def crops(objects):
    return [jd.crop(g, b, sb) for g, b, _, sb in objects]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--sets", nargs="+", default=["inpaint", "inpaint-gan"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--workers", type=int, default=0, help="accepted for scripts/slurm/*.sh; unused")
    args = ap.parse_args()
    rng = random.Random(0)
    torch.manual_seed(0)

    def fakes(seed):
        return [o for s in args.sets for o in synth_objects(DATA / args.domain / "synth" / s / f"s{seed}_p100", args.domain)]

    real_tr, fake_tr = crops(real_objects(args.domain, "train")), crops(fakes(0))
    xtr = real_tr + fake_tr
    ytr = np.array([1] * len(real_tr) + [0] * len(fake_tr))
    real_va, fake_va = crops(real_objects(args.domain, "val")), crops(fakes(1))
    print(f"train {int(ytr.sum())} real / {int((ytr == 0).sum())} generated; val {len(real_va)} / {len(fake_va)}", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = jd.build_model().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    Xtr, Ytr = jd.to_tensor(xtr), torch.tensor(ytr, dtype=torch.float32)
    Xva = jd.to_tensor(real_va + fake_va)
    yva = np.array([1] * len(real_va) + [0] * len(fake_va))
    pos_weight = torch.tensor([(ytr == 0).sum() / max(1, ytr.sum())], device=dev)

    def scores(X):
        model.eval()
        with torch.no_grad():
            return torch.cat([torch.sigmoid(model(X[i:i + 256].to(dev)))[:, 0].cpu() for i in range(0, len(X), 256)]).numpy()

    from train_judge import auc
    best = (-1, None)
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            x = Xtr[idx].flip(2) if rng.random() < 0.5 else Xtr[idx]
            loss = F.binary_cross_entropy_with_logits(model(x.to(dev))[:, 0], Ytr[idx].to(dev), pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        a = auc(scores(Xva), yva)
        print(f"epoch {ep + 1} loss {loss.item():.3f} val AUC {a:.3f}", flush=True)
        if a > best[0]:
            best = (a, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    model.load_state_dict(best[1])
    s = scores(Xva)
    thr = float(np.quantile(s[yva == 1], 1 - KEEP_REAL))
    out = ARTIFACTS / "realism_judge" / args.domain
    out.mkdir(parents=True, exist_ok=True)
    torch.save(best[1], out / "judge.pt")
    meta = {**vars(args), "val_auc": best[0], "threshold": thr, "keep_real": KEEP_REAL,
            "val_fake_rejected": float((s[yva == 0] < thr).mean()), "n_train_fake": int((ytr == 0).sum())}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
