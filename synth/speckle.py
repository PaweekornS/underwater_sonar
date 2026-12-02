"""Restore SSS speckle inside a generated region.

SSS intensity carries multiplicative speckle: pixel = local mean x a unit-mean random factor whose spread
(the coefficient of variation, CV) is a property of the sonar and the seabed. A generator that works at 256
or 512 px and is resized back to a 60-90 px window loses most of that fine-scale variation, so its output is
smoother than real seabed. This step measures the CV of the real seabed around the object and of the
generated pixels, and multiplies the generated pixels by Gamma-distributed unit-mean noise (the standard
speckle model) so that their CV matches the surroundings.
"""
import cv2
import numpy as np

SPECKLE_SIGMA = 1.5   # px, scale separating speckle from the local mean
MIN_LEVEL = 8.0       # ignore dark shadow / no-data pixels when measuring CV


def _ratio(roi):
    mean = cv2.GaussianBlur(roi, (0, 0), SPECKLE_SIGMA)
    return roi / np.maximum(mean, 1.0), mean


def restore(gray, alpha, win, rng):
    """gray: uint8 image, edited in place inside the window. alpha: float window-sized map of how much of
    each pixel was generated (0 = real, 1 = generated). Returns (target CV, generated CV before)."""
    wx, wy, side = win
    roi = gray[wy:wy + side, wx:wx + side].astype(np.float32)
    r, mean = _ratio(roi)
    ok = mean > MIN_LEVEL
    ctx, gen = ok & (alpha < 0.05), ok & (alpha > 0.9)
    if ctx.sum() < 50 or gen.sum() < 20:
        return None, None
    target, current = float(r[ctx].std()), float(r[gen].std())
    if current < target:
        cv = np.sqrt(target ** 2 - current ** 2)
        k = 1.0 / cv ** 2
        noise = rng.gamma(k, 1.0 / k, size=roi.shape).astype(np.float32)
        roi = roi * (1.0 + alpha * (noise - 1.0))
        gray[wy:wy + side, wx:wx + side] = np.clip(roi, 0, 255).astype(np.uint8)
    return target, current
