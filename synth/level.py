"""Match the seabed level of a generated region to the real seabed around it.

The generator redraws a whole window around the box, including seabed that is not part of the object, and
its seabed brightness can drift from the real surroundings (a visible patch). This step measures the median
of the generated seabed (generated pixels outside the box) and of the real seabed in the window, and scales
the generated pixels by their ratio. The gain is multiplicative, so the object's contrast against its own
seabed is kept, as SSS intensity is a product of seabed level and target strength.
"""
import numpy as np

MIN_LEVEL = 8.0       # ignore shadow / no-data pixels when measuring levels
MAX_GAIN = 2.0


def match(gray, alpha, win, box):
    """gray: uint8 image, edited in place inside the window. alpha: window-sized generated weight
    (0 = real, 1 = generated). box: object box in image coordinates. Returns the applied gain or None."""
    wx, wy, side = win
    roi = gray[wy:wy + side, wx:wx + side].astype(np.float32)
    inbox = np.zeros(roi.shape, bool)
    x0, y0, x1, y1 = box
    inbox[max(0, y0 - wy):max(0, y1 - wy), max(0, x0 - wx):max(0, x1 - wx)] = True
    ok = roi > MIN_LEVEL
    ctx, gen = ok & (alpha < 0.05), ok & (alpha > 0.9) & ~inbox
    if ctx.sum() < 50 or gen.sum() < 20:
        return None
    gain = float(np.clip(np.median(roi[ctx]) / max(np.median(roi[gen]), 1.0), 1 / MAX_GAIN, MAX_GAIN))
    roi = roi * (1.0 + alpha * (gain - 1.0))
    gray[wy:wy + side, wx:wx + side] = np.clip(roi, 0, 255).astype(np.uint8)
    return gain
