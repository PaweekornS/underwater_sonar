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
