"""Paper figures and tables from results/*.json and results/realism/*.json only (no hand-typed numbers).

Fig. 1  gain_vs_objects.pdf   naive - baseline test mAP50 (mean, 95% CI over paired seeds) against real
                              objects per class in the training subset, one line per domain.
Fig. 2  realism_vs_utility.pdf  KID of the synthetic objects (x) against the test mAP50 change over baseline
                              at 100% real (y), one point per (domain, method).
Table 1 table_main.tex        test mAP50 at 100% real per method and domain, with paired t-test p.
Table 2 table_realism.tex     FID, KID, CMMD, precision/recall/density/coverage per method and domain.

Usage: python tools/figures.py --results results --out paper/figs
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import t as student_t, ttest_rel  # noqa: E402

DOMAINS = ["cylinder2", "aquascan", "mine"]
LABEL = {"cylinder2": "Cylinder2", "aquascan": "AquaScan-1K", "mine": "Mine"}
COLOR = {"cylinder2": "#1f77b4", "aquascan": "#2ca02c", "mine": "#d62728"}
N_CLASSES = {"cylinder2": 2, "aquascan": 1, "mine": 2}
# method key in the results -> (paper name, realism set prefix)
METHODS = {"naivex1": ("Copy-paste", "naive"), "inpaintx1": ("Diffusion", "inpaint"),
           "inpaint-ganx1": ("GAN", "inpaint-gan"),
           "inpaint-p1d06k-speckle-hlx1": ("Diffusion + post", "inpaint-p1d06k-speckle-hl")}
# phase-1 frozen generator vs. its raw output and the LoRA-rank ablation (realism only, mean of seeds 0 and 1)
ABLATION = [("Diffusion r16, raw", "inpaint-p1d06k"), ("+ speckle", "inpaint-p1d06k-speckle"),
            ("+ speckle + highlight", "inpaint-p1d06k-speckle-hl"), ("r64, + post", "inpaint-r64d06k-speckle-hl"),
            ("r128, + post", "inpaint-r128d06k-speckle-hl")]


def load(results):
    runs = [json.loads(p.read_text()) for p in Path(results).glob("*.json")]
    cells = defaultdict(dict)  # (domain, real, cfg) -> {seed: run}
    for r in runs:
        if r.get("model") != "yolon" or r.get("aug") != "on" or r.get("synth_only") or r.get("schedule", "mix") != "mix":
            continue
        cfg = r["synth_dir"] + (f"x{r['ratio']:g}" if r["synth"] != "none" else "")
        cells[(r["domain"], r["real"], cfg)][r["seed"]] = r
    return cells


def paired(cells, domain, real, cfg, split="test", metric="map50"):
    a, b = cells.get((domain, real, cfg), {}), cells.get((domain, real, "none"), {})
    seeds = sorted(set(a) & set(b))
    x = np.array([a[s][split][metric] for s in seeds])
    y = np.array([b[s][split][metric] for s in seeds])
    return x, y


def objects_per_class(domain, pct, splits="data/splits"):
    """Expected labelled objects per class in a pct% subset (subsets are stratified, so this is the full train
    count scaled; per-seed counts differ by a few objects)."""
    rep = json.loads((Path(splits) / domain / "report.json").read_text())
    total = sum(rep["splits"]["train"]["boxes"].values())
    return total * pct / 100 / N_CLASSES[domain]


def fig_gain(cells, out):
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for d in DOMAINS:
        xs, ms, lo, hi = [], [], [], []
        for real in (0.05, 0.1, 0.15, 0.25, 0.5, 1.0):
            a, b = paired(cells, d, real, "naivex1")
            if len(a) < 2:
                continue
            diff = a - b
            half = student_t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
            xs.append(objects_per_class(d, real * 100))
            ms.append(diff.mean())
            lo.append(diff.mean() - half)
            hi.append(diff.mean() + half)
        ax.plot(xs, ms, "o-", color=COLOR[d], label=LABEL[d], ms=3, lw=1.2)
        ax.fill_between(xs, lo, hi, color=COLOR[d], alpha=0.15, lw=0)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("real objects per class")
    ax.set_ylabel(r"$\Delta$ mAP50, copy-paste")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "gain_vs_objects.pdf")
    fig.savefig(out / "gain_vs_objects.png", dpi=200)


def fig_realism(cells, realism, out):
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    marker = {"Copy-paste": "s", "Diffusion": "o", "GAN": "^", "Diffusion + post": "D"}
    for d in DOMAINS:
        for cfg, (name, prefix) in METHODS.items():
            rf = Path(realism) / f"{d}__{prefix}__s0_p100.json"
            a, b = paired(cells, d, 1.0, cfg)
            if not rf.exists() or len(a) < 2:
                continue
            ax.scatter(json.loads(rf.read_text())["kid"], (a - b).mean(), marker=marker[name], color=COLOR[d], s=22)
    ax.axhline(0, color="k", lw=0.6)
    for name, m in marker.items():
        ax.scatter([], [], marker=m, color="gray", label=name, s=22)
    for d in DOMAINS:
        ax.plot([], [], color=COLOR[d], label=LABEL[d])
    ax.set_xlabel("KID (lower = more realistic)")
    ax.set_ylabel(r"$\Delta$ mAP50 vs. baseline")
    ax.legend(frameon=False, fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "realism_vs_utility.pdf")
    fig.savefig(out / "realism_vs_utility.png", dpi=200)


def table_main(cells, out):
    rows = []
    cfgs = [("none", "Real + aug. (baseline)")] + [(k, v[0]) for k, v in METHODS.items()]
    cfgs += [(k[:-2] + "x0.25", v[0] + r" $\times$0.25") for k, v in METHODS.items()]
    for cfg, name in cfgs:
        cols = []
        for d in DOMAINS:
            runs = cells.get((d, 1.0, cfg), {})
            v = np.array([r["test"]["map50"] for r in runs.values()])
            if not len(v):
                cols.append("--")
                continue
            s = f"{v.mean():.3f}$\\pm${v.std(ddof=1):.3f}".replace("0.", ".")
            if cfg != "none":
                a, b = paired(cells, d, 1.0, cfg)
                p = ttest_rel(a, b).pvalue
                delta = f"{abs((a - b).mean()):.3f}".replace("0.", ".")
                s += f" ({'+' if (a - b).mean() >= 0 else '$-$'}{delta}{'$^*$' if p < 0.05 else ''})"
            cols.append(s)
        rows.append(f"{name} & " + " & ".join(cols) + r" \\")
    head = r"\begin{tabular}{lccc}" "\n" r"\toprule" "\n" r"Method & Cylinder2 & AquaScan-1K & Mine \\" "\n" r"\midrule"
    (out / "table_main.tex").write_text(head + "\n" + "\n".join(rows) + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n")


def table_realism(realism, out):
    rows = []
    for d in DOMAINS:
        for name, prefix in [("Real train", "real-train")] + [(v[0], f"{v[1]}__s0_p100") for v in METHODS.values()]:
            f = Path(realism) / f"{d}__{prefix}.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            rows.append(f"{LABEL[d]} & {name} & {r['fid']:.1f} & {r['kid']:.3f} & {r['cmmd']:.3f} & "
                        f"{r['precision']:.2f} & {r['recall']:.2f} & {r['density']:.2f} & {r['coverage']:.2f}" + r" \\")
    head = (r"\begin{tabular}{llccccccc}" "\n" r"\toprule" "\n"
            r"Domain & Set & FID$\downarrow$ & KID$\downarrow$ & CMMD$\downarrow$ & P$\uparrow$ & R$\uparrow$ & "
            r"D$\uparrow$ & C$\uparrow$ \\" "\n" r"\midrule")
    (out / "table_realism.tex").write_text(head + "\n" + "\n".join(rows) + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n")


def table_ablation(realism, out):
    """KID and coverage (mean of seeds 0, 1) for the post-processing steps and LoRA rank of the frozen generator.
    C2ST is a development metric only and is not reported."""
    rows = []
    for name, prefix in ABLATION:
        cols = []
        for d in DOMAINS:
            rs = [json.loads(f.read_text()) for f in Path(realism).glob(f"{d}__{prefix}__s[01]_p100.json")]
            cols.append(f"{np.mean([r['kid'] for r in rs]):.3f} / {np.mean([r['coverage'] for r in rs]):.2f}"
                        if rs else "--")
        rows.append(f"{name} & " + " & ".join(cols) + r" \\")
    head = (r"\begin{tabular}{lccc}" "\n" r"\toprule" "\n"
            r"Variant (KID$\downarrow$ / C$\uparrow$) & Cylinder2 & AquaScan-1K & Mine \\" "\n" r"\midrule")
    (out / "table_ablation.tex").write_text(head + "\n" + "\n".join(rows) + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n")


def write_table(out, name, spec, header, rows):
    body = [r"\begin{tabular}{" + spec + "}", r"\toprule", header + r" \\", r"\midrule", *rows, r"\bottomrule",
            r"\end{tabular}"]
    (out / name).write_text("\n".join(body) + "\n")


def table_data(splits, out):
    """Images (empty images) and objects per split, from data/splits/<domain>/report.json."""
    rows = []
    for d in DOMAINS:
        sp = json.loads((Path(splits) / d / "report.json").read_text())["splits"]
        cells = []
        for s in ("train", "val", "test"):
            n, e, b = sp[s]["images"], sp[s]["empty"], sum(sp[s]["boxes"].values())
            cells.append(f"{n} ({e}) / {b}" if e else f"{n} / {b}")
        rows.append(f"{LABEL[d]} & {N_CLASSES[d]} & " + " & ".join(cells) + r" \\")
    write_table(out, "table_data.tex", "lcccc", r"Dataset & Cls. & Train & Val & Test", rows)


FORWARD = [("none", "Real + aug."), ("naivex1", "Copy-paste"), ("box-seax1", "+ seafloor placement"),
           ("box-sea-mirrorx1", "+ shadow away from nadir"), ("box-sea-mirror-rangex1", "+ range-consistent"),
           ("box-sea-mirror-range-blendx1", "+ blending"), ("oursx1", "Signature cut + physics")]


def table_forward(cells, out, real=0.25):
    """Forward selection of physics steps at 25% real: test mAP50 change over the baseline."""
    rows = []
    for cfg, name in FORWARD:
        cols = []
        for d in DOMAINS:
            if cfg == "none":
                v = np.array([r["test"]["map50"] for r in cells.get((d, real, "none"), {}).values()])
                cols.append(f"{v.mean():.3f}" if len(v) else "--")
                continue
            a, b = paired(cells, d, real, cfg)
            if len(a) < 2:
                cols.append("--")
                continue
            p = ttest_rel(a, b).pvalue
            diff = (a - b).mean()
            cols.append(f"{'+' if diff >= 0 else '$-$'}{abs(diff):.3f}{'$^*$' if p < 0.05 else ''}")
        rows.append(f"{name} & " + " & ".join(cols) + r" \\")
    write_table(out, "table_forward.tex", "lccc", r"Method & Cylinder2 & AquaScan-1K & Mine", rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="paper/figs")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cells = load(args.results)
    fig_gain(cells, out)
    fig_realism(cells, Path(args.results) / "realism", out)
    table_main(cells, out)
    table_realism(Path(args.results) / "realism", out)
    table_ablation(Path(args.results) / "realism", out)
    table_data(args.splits, out)
    table_forward(cells, out)
    print("written to", out)


if __name__ == "__main__":
    main()
