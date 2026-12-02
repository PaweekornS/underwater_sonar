"""Phase-1 table: KID and C2ST AUC per set and domain from results/realism/*.json, averaged over seeds, with
the phase-1 targets checked (C2ST < .85; KID closes >= 70% of the real-floor -> naive gap).

Usage: python tools/p1_table.py [--filter p1]
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DOMAINS = ("cylinder2", "mine", "aquascan")
C2ST_TARGET, GAP_TARGET = 0.85, 0.70


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--filter", default="", help="substring a set name must contain (plus real-train, naive)")
    args = ap.parse_args()
    acc = defaultdict(lambda: defaultdict(list))  # method -> domain -> [(kid, c2st, n)]
    for f in (REPO / "results" / "realism").glob("*__*.json"):
        r = json.loads(f.read_text())
        if "kid" not in r or "c2st_auc" not in r:
            continue
        method = re.sub(r"/s\d+_p100$", "", r["set"])
        acc[method][r["domain"]].append((r["kid"], r["c2st_auc"], r["n_objects"]))
    mean = {m: {d: tuple(sum(v[i] for v in vs) / len(vs) for i in range(3)) + (len(vs),) for d, vs in dd.items()}
            for m, dd in acc.items()}
    floor = {d: mean["real-train"][d][0] for d in DOMAINS}
    naive = {d: mean["naive"][d][0] for d in DOMAINS}
    print(f"{'set':34s}" + "".join(f"{d:>26s}" for d in DOMAINS) + "  pass")
    for m in sorted(mean, key=lambda m: (m not in ("real-train", "naive"), m)):
        if args.filter and args.filter not in m and m not in ("real-train", "naive"):
            continue
        cells, ok = [], True
        for d in DOMAINS:
            if d not in mean[m]:
                cells.append(f"{'-':>26s}")
                ok = False
                continue
            kid, auc, n, seeds = mean[m][d]
            closed = (naive[d] - kid) / max(naive[d] - floor[d], 1e-9)
            good = auc < C2ST_TARGET and closed >= GAP_TARGET
            ok &= good
            cells.append(f"{kid:.3f} {auc:.2f} {closed:+4.0%} n{n:<4.0f}x{seeds}{'*' if good else ' '}")
        print(f"{m:34s}" + "".join(f"{c:>26s}" for c in cells) + ("  YES" if ok else ""))
    print("\ncell = KID, C2ST AUC, share of the floor->naive KID gap closed, objects, seeds; * = meets both targets")


if __name__ == "__main__":
    main()
