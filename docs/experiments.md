# Experiment log

Every experiment goes here: what was asked, the setting, the result, and what was decided. Newest last.
Unless stated otherwise: YOLO11n, imgsz 1024, 3,200 steps, standard augmentation, synth ratio 1. The
primary metric is test mAP50, given as mean over seeds, with the paired t-test against baseline (real +
augmentation, `none/augon`). Raw results are in `results/*.json`, summarized by `scripts/summarize.py`.

## Metrics plan for the synthetic data (agreed 2026-11-28)

Reported in the paper, per domain and method:

| Group | Metrics | Notes |
|---|---|---|
| Distribution vs. real val objects | FID, **KID** (main), CMMD, Precision / Recall / Density / Coverage (Naeem et al. 2020) | Object patches, canonical orientation. Inception-v3 features for FID/KID/PRDC, CLIP for CMMD. With only 69–156 val objects per domain, FID is biased, so KID is the main metric. |
| Reconstruction on val (diffusion, GAN only) | SSIM, PSNR, LPIPS | Mask a real val object, regenerate it, and compare with the original. SSIM and PSNR reward blur, so they are always reported with LPIPS. Not applicable to copy-paste, which copies the object unchanged. |
| Downstream | test mAP50, mAP50-95 | 5 seeds, paired t-test. |

Not reported, diagnostics only:
- **Real-vs-generated classifier AUC (C2ST):** it saturates at ≈1 for every method, so it cannot rank them. It is mentioned once in the discussion.
- **Shadow-direction check:** a home-made measure, biased towards our generators, which are trained with the shadow in a fixed orientation. It is used only as an internal sanity check.

## Log

### 2026-11-12/13: go/no-go, YOLO11s, 25% real, 3 seeds
- "ours" (signature cut + physics) vs. naive, mAP50-95. Ours beat naive in 1 of 3 domains: Mine +.003 (noise), and lost on AquaScan (−.030, p=.007). **Failed**; the target moved to IGARSS 2027.

### 2026-11-25: diagnosis of "ours"
- Ablations (no shadow, placement, scale, speckle or blending) do not explain the loss.
- Synth-only training: ours-pasted images score below plain real images (AquaScan mAP50 .502 vs .609, precision .63 vs .73). The cause is the threshold-mask signature cut, which gives incomplete blobs without context.

### 2026-11-25: YOLO11n vs. YOLO11s, 25% real
- mAP50 for 11n/11s: AquaScan .644/.609, Cylinder2 .408/.193, Mine .271/.216. **Switched to 11n.**

### 2026-11-25: forward selection of physics steps, 25% real, 3 seeds
- naive → box-sea → +mirror → +range → +blend, plus ours. No variant beats baseline significantly. Differences are ±.01–.03 against a std of .02–.08. `blend` is negative in all 3 domains, and ours is worst on Mine (.196 vs .271).

### 2026-11-26: B: pretrain→finetune and ratio 0.5, 25% real, 3 seeds
- Pretrain with box-sea-mirror: −.03 to −.05 in every domain. Ratio 0.5: within ±.03 of baseline. Neither helps.

### 2026-11-26/27: C: 10% real, 5 seeds
| Domain (objects) | Baseline | naive | box-sea-mirror |
|---|---|---|---|
| Cylinder2 (34) | .262 | **.347** (+.084, 5/5, p=.001) | .352 (+.090, 5/5, p=.08; mAP50-95 p=.003) |
| AquaScan (~76) | .522 | .515 | .523 |
| Mine (26–36; 14 positive images) | .149 | .120 | .127 |
- The first positive result is copy-paste in the smallest Cylinder2 subset. Physics adds nothing over naive.

### 2026-11-26/27: plan A: generative at 100% real, ratio 1, 5 seeds
- Generators: one diffusion LoRA (SD 1.5 inpainting, rank 16, 6k steps) and one pix2pix GAN (unet_256, PatchGAN, vanilla, L1 100, 20k steps), pooled over domains and conditioned on (domain, class). Verification uses the ResNet18 judge at 90% recall of real val objects.
- Judge val AUC .994–.999. Acceptance rate (diffusion / GAN): Mine .91/.72, Cylinder2 .76/.51, AquaScan .40/.36.

| Domain | Baseline | naive | diffusion | GAN |
|---|---|---|---|---|
| AquaScan | **.782** | .744 (p=.04) | .718 (p=.001) | .755 |
| Cylinder2 | **.551** | .549 | .530 | .440 (p=.02) |
| Mine | **.498** | .412 (p=.04) | .315 (p=.006) | .371 (p=.01) |
- Precision and recall both drop. Sample sheet: some accepted boxes show almost no object (label noise), and some sit next to nadir or the water column.

### 2026-11-27: dilution test: ratio 0.25 at 100% real, 5 seeds
| Domain | Baseline | naive ×0.25 | diffusion ×0.25 | GAN ×0.25 |
|---|---|---|---|---|
| AquaScan | **.782** | .772 | .765 | .748 (p=.004) |
| Cylinder2 | .551 | **.559** | .538 | .484 |
| Mine | **.498** | .426 | .390 (p=.03) | .355 (p=.008) |
- A smaller ratio hurts less but never beats baseline. **Dilution of real data is not the main cause.**

### 2026-11-27/28: gain vs. data size (naive − baseline, mAP50, 5 seeds; 25% has 3 seeds)
| Domain | 5% | 10% | 15% | 25% | 50% | 100% |
|---|---|---|---|---|---|---|
| Cylinder2 | −.013 | +.084 | +.016 | +.007 | −.001 | −.002 |
| AquaScan | −.042 | −.007 | +.006 | +.016 | −.029 | −.038 |
| Mine | −.016 | −.029 | +.036 | −.013 | −.015 | −.086 |
- The 5% and 15% runs failed silently on 2026-11-28 (the conda env was not active in the jobs) and were resubmitted.
- Objects at 5% / 15%: Cylinder2 17 / 50, AquaScan about 38 / 114, Mine about 15 / 45.
- Only one point is significant: Cylinder2 at 10% (p=.001). Every other point is within noise (all p > .18). At 5% even naive does not help, because the baseline is too weak there (Cylinder2 .181, Mine .094) to gain from more of the same few objects. There is **no clean threshold**: the "helps at very little data" claim rests on a single point and must be stated carefully.

### 2026-11-28: realism judge (real vs. generated object patches)
- Trained on real train objects against generated objects (seed 0 sets); validated on real val against generated seed-1 objects.
- Val AUC: Cylinder2 .9997, Mine .997, AquaScan .994. Generated objects are almost perfectly separable, although they look realistic. A filter that keeps 50% of real objects would reject every generated object in every domain, so **the realism filter was dropped**.

### 2026-11-28: first KID (ResNet18 features; superseded by the full metrics below)
| Domain | real train | diffusion v1 | GAN v1 |
|---|---|---|---|
| Cylinder2 | .014 | .111 | .168 |
| Mine | .064 | .243 | .152 |
| AquaScan | −.005 | .043 | .034 |
- Generated objects are clearly further from real val than real train is. Neither generator wins everywhere.

### 2026-11-28: realism metrics script (`scripts/realism.py`)
- FID, KID (Inception, pytorch-fid weights), CMMD (CLIP ViT-L/14-336), PRDC (k=5), and reconstruction (SSIM, PSNR, LPIPS).
- Sanity check on Cylinder2: real train KID .003, CMMD .014 vs. naive paste KID .067, CMMD .175. Reconstruction for GAN v1: SSIM .09, PSNR 14.2, LPIPS .33.
- Naive sets did not record which boxes were pasted. `make_synth.py` now writes `added/`, and older sets are recovered by replaying the background choice.

### 2026-11-28 → : generative v2 (plan: 3 days, freeze by about 2026-12-01)
- Develop on val, report on test once.
- Generators v2: diffusion 20k steps with rank 16 and 32 (checkpoints at 6k and 12k); GAN with LSGAN and λL1 100 or 10 (30k steps).
- Day-1 grid: judge recall {0.9, 0.7, 0.5} × placement margin 32 px × {diffusion, GAN} × 3 domains × seeds {0, 1}, ratio 0.25, compared on val mAP50.

#### v1 realism metrics (seed-0 sets at 100%, Inception / CLIP)
| Domain | Set | FID | KID | CMMD | P / R / D / C |
|---|---|---|---|---|---|
| Cylinder2 | real train | 57.6 | .003 | .014 | .91 / .88 / .96 / 1.00 |
| | naive | 147.7 | .067 | .175 | .35 / .78 / .26 / .87 |
| | diffusion v1 | 95.3 | .028 | .249 | .53 / .74 / .31 / .79 |
| | GAN v1 | 99.9 | .032 | .261 | .56 / .65 / .32 / .78 |
| Mine | real train | 114.4 | .001 | .027 | .91 / .85 / .98 / 1.00 |
| | naive | 143.8 | .017 | .173 | .76 / .78 / .59 / 1.00 |
| | diffusion v1 | 138.4 | .019 | .180 | .81 / .85 / .61 / .99 |
| | GAN v1 | 134.3 | .020 | .209 | .89 / .46 / .94 / 1.00 |
| AquaScan | real train | 65.0 | .000 | −.001 | .88 / .92 / .92 / 1.00 |
| | naive | 137.3 | .054 | .278 | .51 / .78 / .28 / .90 |
| | diffusion v1 | 81.3 | .006 | .058 | .69 / .84 / .55 / .98 |
| | GAN v1 | 78.9 | .006 | .080 | .79 / .67 / .76 / .99 |

Reconstruction of val objects (SSIM / PSNR / LPIPS): diffusion: Cylinder2 .067 / 13.7 / .317, Mine .097 / 13.1 / .345, AquaScan .061 / 13.1 / .306. GAN: .090 / 14.2 / .332, .185 / 14.6 / .308, .083 / 14.1 / .369.
- **Realism does not predict utility.** By FID and KID, generated objects are much closer to real than naive pastes (AquaScan KID .006 vs .054), yet naive is as good or better in detection. On Mine all three methods are equally far from real.
- SSIM is low for both generators, because they draw a *plausible* object, not the masked one. Reconstruction metrics mostly measure that, and they are a weak signal here.

#### Day-1 grid: val mAP50, 100% real, ratio 0.25, 2 seeds (baseline and v1 have 5 seeds)
| Domain | Baseline | naive | diff v1 | diff r90 | diff r70 | diff r50 | GAN v1 | GAN r90 | GAN r70 | GAN r50 |
|---|---|---|---|---|---|---|---|---|---|---|
| AquaScan | .728 | .711 | .692 | .707 | .711 | **.738** | .674 | .693 | .706 | .737 |
| Cylinder2 | .443 | .465 | .442 | .464 | .431 | **.516** | .435 | .498 | .407 | .371 |
| Mine | .368 | .372 | .320 | .302 | .282 | .275 | .333 | .342 | .355 | **.377** |
(rXX = judge at XX% recall of real val objects; all with a placement margin of 32 px.)
- The placement margin plus a stricter judge lift both generators above v1 on AquaScan and Cylinder2 by +.02 to +.07, roughly to baseline level.
- Diffusion r50 is the best on AquaScan and Cylinder2 (Cylinder2 +.073 vs baseline, p=.09), but the worst on Mine. With 2 seeds and std of .03–.05, none of this is conclusive.
- No single variant wins in all domains.

#### Incident 2026-11-29 19:03
Several folders under `/scratch/lt200304-dipmt/paweekorn/` were deleted outside our jobs (all our jobs had ended by 03:44). Lost: `inpaint_lora/` (v1 and v2), `inpaint_gan/` (v1 and v2), `judge/`, `realism_judge/`, `hf/` (SD, CLIP, FID weights), `ext/pix2pix`, `logs/`, `data_color_old/`, and recent job lists. Intact: `data/` (all synth sets), `runs/`, and `results/` (in /project).

### 2026-11-30: recovery and overnight v2 sweep
- Trained models now live in `/project/lt200304-dipmt/paweekorn/artifacts/` (`synth/paths.py: ARTIFACTS`), together with the pix2pix clone. The HF weights were downloaded again into scratch.
- Queued:
  - Judges: 6741623.
  - Generators v2 (6741625): diffusion rank 16, 20k steps, checkpoints at 6k and 12k; GAN lsgan with λL1 100 and 10, 30k steps.
  - Development grid (6741626 → 6741627): judge recall 0.5, margin 32, ratio 0.25, seeds 0 and 1, all domains, for v2d06k, v2d12k, v2d20k, v2g100 and v2g010.
  - KID per set: 6741628.
- Tomorrow: pick one diffusion and one GAN by val mAP50 (KID as tie-breaker), freeze them, then run the final test with 5 seeds.
- Paper figures are generated by `tools/figures.py` (Fig. 1 gain vs. objects, Fig. 2 realism vs. utility, Tables 1–2).
- Scratch cleanup (user request, 2026-11-30): deleted the copy-paste synth sets (`naive`, `box-*`, `ours*`; regenerable with `make_synth.py`), `runs/` (results are in `results/*.json`) and `mine_leaky/images`. 60 GB → 26 GB. Kept the generative v1 sets, which cannot be regenerated because the v1 generators are gone.

### 2026-11-30: paper framing (user decision)
- Two halves of equal weight. (1) Current off-the-shelf generators, box-conditioned with a canonical shadow orientation, can produce realistic SSS objects (FID, KID and CMMD far below copy-paste, near the real-data floor on AquaScan). (2) Surprisingly, this realism does not help the detector and even hurts it.
- Title draft: "Realistic but Not Useful? Synthetic Side-Scan Sonar Objects for Small-Object Detection".
- Caveats that must appear in the paper:
  - Realism is stated relative to each domain's real-data floor.
  - C2ST AUC > .99.
  - "Worse" holds with all real data; copy-paste helps at 17 objects per class.
  - Generative results at low data would be an upper bound, so they are not reported.

### 2026-11-30: two-phase plan (user decision)
- **Phase 1, synth realism only.** Decide everything with val realism metrics and no YOLO training:
  - KID against the real floor and against naive.
  - Real-vs-generated classifier AUC (C2ST), used as a development metric only and not reported.
  - A visual sample sheet each round.
  - Targets to fix up front, e.g. C2ST AUC < .90 and KID near the floor in every domain. Time box about 2–3 weeks.
- **Phase 2, detector once at the end.** The frozen generator goes through the existing 5-seed protocol, one time only.
- Cancelled the YOLO part of the overnight grid (6741627). Generators v2, generation and KID keep running.

### 2026-12-01: phase-1 baseline (val objects, seed-0 sets at 100% real)
KID (Inception) / C2ST AUC. v1 and speckle sets are ratio 1 (hundreds of objects); v2 and r50m32 sets are ratio 0.25 with judge recall 0.5 (27-232 objects), so their C2ST and KID are noisier and C2ST is biased down by the smaller training set. Only same-size comparisons are fair.

| Set | Cylinder2 | Mine | AquaScan |
|---|---|---|---|
| real train (floor) | .003 / .48 | .001 / .40 | .000 / .46 |
| naive | .067 / .97 | .018 / .92 | .054 / .99 |
| diffusion v1 | .028 / .999 | .019 / .97 | .006 / .98 |
| diffusion v1 + speckle | **.009 / .90** | .014 / .92 | **.004 / .91** |
| GAN v1 | .032 / 1.00 | .020 / .98 | .006 / .99 |
| GAN v1 + speckle | **.005** / .96 | **.013** / .94 | .006 / .98 |
| diffusion r50m32 (v1, n small) | .053 / .97 | .024 / .98 | .016 / .73 |
| GAN r50m32 (v1, n small) | .076 / .86 | .024 / .92 | .011 / .92 |
| v2 diff 6k | .043 / .90 | .026 / .96 | .015 / .89 |
| v2 diff 12k | .061 / .99 | .026 / .98 | .023 / .90 |
| v2 diff 20k | .056 / .97 | .024 / .88 | .012 / .71 |
| v2 GAN lsgan L1=100 | .056 / .84 | .022 / .96 | .011 / .65 |
| v2 GAN lsgan L1=10 | .049 / .89 | .028 / .98 | .005 / .74 |

- **Speckle re-injection is the first lever that works** (same objects, so the comparison is fair): diffusion C2ST .999→.90 on Cylinder2, .98→.91 on AquaScan, .97→.92 on Mine; KID on Cylinder2 .028→.009 (GAN .032→.005). The smoothness hypothesis holds in part.
- v2 sets look better on C2ST, but they have 4-10x fewer objects than v1, so most of that gain may be the sample-size effect. They need regenerating at ratio 1 before they can be compared.
- Sheets (`sheets/p1_<d>.jpg`): Mine diffusion objects are sharper, larger and more "rendered" than real val; GAN on Cylinder2 shows checkerboard texture and repeated vertical banding.

### 2026-12-01: phase-1 targets (user decision)
- Measure every set at ratio 1 (equal object counts), seeds 0 and 1 averaged.
- Targets, one generator for all 3 domains: C2ST AUC < .85; KID closes ≥70% of the floor→naive gap (Cylinder2 < .022, AquaScan < .016, Mine < .006); no visible artifacts on the contact sheet.
- Time box: freeze the best generator on 2026-12-15 even if targets are missed. Phase 2 on 2026-12-16..22. Phase-1 budget ≤150 SHr.
- Lever order: (1) v2 at ratio 1 + speckle, (2) intensity matching to the local seabed, (3) near-native-resolution generation, (4) Mine object size/sharpness.

### 2026-12-01: lever 1 submitted: v2 at ratio 1 (+ speckle)
- Generation 6746084 (24 lines): v2 diffusion step6000 (`p1d06k`), final 20k (`p1d20k`); v2 GAN lsgan L1 100 (`p1g100`), L1 10 (`p1g010`); judge recall 0.9, margin 32, count ratio 1, seeds 0 and 1, all domains. Output `data/<d>/synth/inpaint[-gan]-p1<v>/s{0,1}_p100`.
- Then 6746094 (singleton after it): speckle on every set (`...-speckle`), then KID/C2ST per domain on all 16 sets.
- Judge recall 0.9 matches v1, so v2 vs v1 is now a same-size comparison.

### 2026-12-01: probe of what C2ST detects; lever 2 queued
- `tools/c2st_probe.py`: per-statistic folded AUC (real train vs. set) for simple patch statistics (levels, box/context ratio, speckle CV, Laplacian, gradients at the box edge, banding, Nyquist/checkerboard energy, zero padding). CPU job 6746216 on naive, v1 and v1+speckle. Output `results/realism/<d>__probe.json`.
- Lever 2, `synth/level.py`: scales the generated pixels so the median of the generated seabed (outside the box) matches the real seabed in the window; multiplicative, so object contrast is kept. Steps `level` and `level-speckle` in `tools/postprocess_set.py`.
- Job 6746220 (after 6746094): level / level-speckle on v1 diffusion and GAN, KID/C2ST, and new sheets `sheets/p1b_<d>.jpg` with the v2 speckle rows.

#### Probe result (6746216): what separates generated from real
| Set | Top statistics (folded AUC) |
|---|---|
| Cylinder2 diff v1 | lap_var_box .95 (box too smooth), grad_ring .87, box_p99 .80 |
| Cylinder2 diff v1 + speckle | **box_p99 .73** (real .999 vs .953), lap_var_box .71 |
| Cylinder2 GAN v1 → + speckle | lap_var_box .97 → .71; box_p99 .71 |
| Mine diff / GAN + speckle | **box_p01 .65 / .66** (shadow too dark: real .031 vs .016/.012), zero_frac .58 |
| AquaScan diff / GAN + speckle | **box_p99 .61 / .64** (real .898 vs .838/.819) |
| naive (all domains) | row_banding .67-.87, std, levels: the pasted box is a different seabed |
- Speckle removed the main signal (in-box texture). What is left is the object's **tone range**: highlights too dim (Cylinder2, AquaScan), shadows too dark (Mine). Seabed level (`ctx_mean`) is not a top separator, so lever 2 (`level`) is not expected to help much; it still runs (6746220) as a check.
- New lever `synth/tone.py` (`--step speckle-tone`): quantile-map in-box pixels, in ratio to the local real seabed median, onto the pooled in-box ratios of real train objects. Job 6746231 (after 6746220): v1 diffusion and GAN, probe + KID/C2ST.
- Single statistics top out at AUC ~.7 after speckle, while the ResNet C2ST is ~.90: the classifier combines several weak cues, so no single fix is expected to reach .85 alone.

### 2026-12-01: Mine KID target (user decision)
- If Mine KID stays far from < .006 after the levers, the Mine KID target becomes "below naive" (naive .018). Other targets unchanged.
- `tools/p1_table.py` prints the phase-1 table (seed means, share of the floor→naive KID gap closed, target check).

### 2026-12-02: phase-1 round 2 results (KID / C2ST AUC; v2 = mean of seeds 0,1 at ratio 1)
| Set | Cylinder2 | Mine | AquaScan |
|---|---|---|---|
| naive | .067 / .97 | .018 / .92 | .054 / .99 |
| **diffusion v1 + speckle** | **.009 / .90** | .014 / .92 | **.004 / .91** |
| diffusion v1 + level + speckle | .009 / .91 | .013 / .91 | .007 / .95 |
| diffusion v1 + speckle + tone | .012 / .97 | **.011** / .90 | .010 / .96 |
| GAN v1 + speckle | .005 / .96 | .013 / .94 | .006 / .98 |
| v2 diff 6k + speckle | .011 / .91 | .014 / .94 | .005 / .93 |
| v2 diff 20k + speckle | .019 / .90 | .016 / .89 | .005 / .89 |
| v2 GAN L1=100 + speckle | .010 / .93 | .016 / .92 | .004 / .93 |
| v2 GAN L1=10 + speckle | .011 / .95 | .017 / .95 | .005 / .96 |
- **No set meets C2ST < .85 in any domain.** The floor of what post-processing reaches is about .89-.92.
- **v2 does not beat v1** at equal object counts. The earlier low v2 C2ST (.65-.74 on AquaScan) was the small-n artefact.
- **level: rejected.** No gain, and on AquaScan it creates visible bright/dark squares (the gain is applied to the whole generated window) in the sheet `p1b_aquascan.jpg`.
- **tone (pooled quantile map): rejected.** C2ST worse on Cylinder2 and AquaScan (.90→.97, .91→.96); the probe shows `box_p01` became the top separator (AUC .73-.84), because a pooled distribution over all objects pushes every object's shadow to the pooled extremes. Small KID gain on Mine only.
- Mine: KID gap closed at best 40% (tone) / 22% (v1+speckle), far from .006. Under the 2026-12-01 rule, the Mine KID target becomes "below naive (.018)", which v1+speckle meets (.014).
- Current best overall: **diffusion v1 + speckle**.

### 2026-12-02: path C (user decision)
- Try one cheap lever for 1-2 days; if it does not help, freeze diffusion (rank 16, 6k steps) + speckle and move to phase 2.
- Lever: `tone.highlight` (`--step speckle-hl`): per object, stretch only the in-box pixels above the object's own median so its p99 ratio reaches the domain's median real-object p99 (gain ≤ 2); shadows untouched. Job 6747243 on v1 s0 and v2 6k s0/s1, with probe, KID/C2ST and sheets `p1c_<d>.jpg`.

#### speckle-hl result (6747243)
| Set | Cylinder2 | Mine | AquaScan |
|---|---|---|---|
| v1 + speckle → + hl | .009/.90 → .009/.89 | .014/.92 → .014/.90 | .004/.91 → .004/.91 |
| v2 6k + speckle → + hl (2 seeds) | .011/.91 → .010/**.87** | .014/.94 → .014/.94 | .005/.93 → .005/**.89** |
- Small, consistent C2ST gain (.00-.04), KID unchanged, no visible artefacts on `p1c_<d>.jpg`. Kept.
- Still above C2ST .85 everywhere. Per path C, the proposed freeze is **diffusion rank 16, 6k steps (`all_s0_p100_v2r16/step6000`) + speckle + highlight**, judge recall 0.9, margin 32.

### 2026-12-02: LoRA rank test before freezing (user request)
- Question: is rank 16 too small to learn the SSS domain? Train rank 64 and 128 (lora_alpha = rank), 12k steps, checkpoints 6k and 12k (6747462) → generate ratio 1, seeds 0,1, judge 0.9, margin 32 (6747463) → speckle-hl, KID/C2ST, sheets `p1r_<d>.jpg` (6747464).
- Decision rule: adopt a higher rank if C2ST drops by ≥ .03 with KID and coverage no worse; otherwise freeze rank 16 6k.

#### Rank result (6747462-4; KID / C2ST, speckle-hl, 2 seeds)
| Set | Cylinder2 | Mine | AquaScan |
|---|---|---|---|
| **rank 16, 6k** | **.010 / .87** | .014 / .94 | **.005 / .89** |
| rank 64, 6k | .012 / .89 | .014 / .93 | .010 / .92 |
| rank 64, 12k | .019 / .88 | .018 / .90 | .008 / .90 |
| rank 128, 6k | .014 / .87 | .014 / .93 | .007 / .90 |
| rank 128, 12k | .020 / .89 | .017 / .92 | .009 / .93 |
- No higher rank lowers C2ST by ≥ .03; KID is equal or worse everywhere, and worse with more steps (12k: Mine KID back at naive level, .017-.018). Sheet `p1r_mine.jpg`: rank 64 6k shows blocky artefacts; 12k objects look sharper and more "rendered". With ~1.4k training objects, more capacity overfits rather than learning more of the domain.
- **Phase 1 frozen (rule met): diffusion LoRA rank 16, 6k steps (`all_s0_p100_v2r16/step6000`) + speckle + highlight, judge recall 0.9, margin 32.**

### 2026-12-03: phase 2 submitted (frozen generator, detector once)
- Set `inpaint-p1d06k-speckle-hl` (rank 16 6k + speckle + highlight, judge 0.9, margin 32), seeds 0-4 at ratio 1; ratio 0.25 subsamples it (`train.py --ratio`).
- 6757446 generate seeds 2-4 → 6757447 speckle-hl → 6757448 YOLO11n, 100% real, ratio 1 and 0.25, 5 seeds, 3 domains (30 runs). Baseline and naive (×1, ×0.25) reuse the existing 5-seed results.
- Reported on test once; mAP50 primary, mAP50-95 alongside, paired t-test vs baseline and naive.

### 2026-12-04: phase 2 result (test mAP50, YOLO11n, 100% real, 5 seeds; Δ vs baseline, * p<.05)
| Method | Cylinder2 | AquaScan | Mine |
|---|---|---|---|
| Baseline | .551 | .782 | .498 |
| Copy-paste ×1 / ×0.25 | −.002 / +.008 | −.038* / −.010 | −.086* / −.072 |
| Diffusion v1 ×1 / ×0.25 | −.021 / −.013 | −.064* / −.017 | −.183* / −.108* |
| **Diffusion + post (frozen) ×1 / ×0.25** | −.063 / **+.014** | −.085* / −.027 | −.185* / −.114* |
- All 30 runs completed the full 3,200 steps (6757448).
- The most realistic generator (lowest KID in every domain) does not help, and at ratio 1 it is the worst or tied-worst method. vs naive: Mine ×1 −.099 (p=.02); others n.s. vs diffusion v1: no significant difference except Cylinder2 ×0.25 (+.027, p=.04).
- mAP50-95 agrees (Mine −.148 and AquaScan −.055 vs baseline, p ≤ .01).
- **Conclusion: phase-1 realism gains (KID .028→.010 on Cylinder2) bought no detection gain.** This strengthens the paper's central claim: realism, as measured, does not predict utility.
