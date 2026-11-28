# Data splits

These files fix which image goes into each split. Every result in `results/` depends on them, so they are
committed and must not be edited by hand. Each `.txt` file lists image file names, one per line. The images
are in `<data>/<domain>/images/` and are built by `scripts/prepare_data.py`.

| File | Contents |
|---|---|
| `train.txt`, `val.txt`, `test.txt` | the full split |
| `train_s{seed}_p{pct}.txt` | low-data training subset: `pct` % of `train.txt` for `seed` (0–4) |
| `report.json` | split statistics: images, empty images, boxes per class, dropped duplicates |

## Low-data subsets

- **Nested:** 5% ⊂ 10% ⊂ 15% ⊂ 25% ⊂ 50% ⊂ 100% for the same seed. Each seed shuffles the training set
  once, and every subset is a prefix of that order.
- **Stratified:** the shuffle is done per stratum (class, and empty images for Mine), so every subset keeps
  the class balance.
- **Seed-dependent:** the subset changes with the seed. Every config uses the same subset for the same seed,
  so results can be compared pairwise.
- **Val and test are never subsampled.**

## Domains

| Folder | Split |
|---|---|
| `cylinder2/` | official split; train images that are near-duplicates (pHash) of val/test images are removed |
| `mine/` | random 70/15/15 split, stratified, after pHash dedup and after dropping downscaled 416² copies |
| `aquascan/` | random 70/15/15 split, stratified, after pHash dedup |
| `mine_leaky/` | Mine without dedup: a one-off check that duplicate leakage does not explain the gap to prior work; full split only |

## Rebuild

```bash
python scripts/prepare_data.py --raw <raw data dir> --out <prepared data dir>
```

Adding a new percentage to `SUBSET_PCTS` leaves the existing subsets unchanged.
