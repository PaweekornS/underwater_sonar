"""Match the tone range of a generated object to real objects of the same domain.

tools/c2st_probe.py showed that, once speckle is restored, the statistics that still separate generated from
real objects are the in-box extremes: generated highlights are not bright enough (99th percentile) and, on
Mine, generated shadows are too dark (1st percentile). This step works in ratio space (pixel / median of the
real seabed in the window, so seabed brightness does not matter) and quantile-maps the generated in-box
ratios onto the pooled in-box ratios of the domain's real train objects.
"""
import numpy as np

MIN_LEVEL = 8.0
QS = np.linspace(0, 1, 101)


def box_mask(shape, win, box):
    wx, wy, _ = win
    m = np.zeros(shape, bool)
    x0, y0, x1, y1 = box
    m[max(0, y0 - wy):max(0, y1 - wy), max(0, x0 - wx):max(0, x1 - wx)] = True
    return m


def ratios(gray, win, box, ctx):
    """In-box pixel / seabed median, or None. ctx: boolean window mask of real seabed pixels."""
    wx, wy, side = win
    roi = gray[wy:wy + side, wx:wx + side].astype(np.float32)
    ctx = ctx & (roi > MIN_LEVEL)
    if ctx.sum() < 50:
        return None, None, None
    level = float(np.median(roi[ctx]))
    return roi, roi / level, level


def reference(objects, window):
    """Quantiles of in-box ratio over real objects. objects: (gray, box); window: box -> (wx, wy, side)."""
    vals = []
    for g, b in objects:
        win = window(b, g.shape[1], g.shape[0])
        inbox = box_mask((win[2], win[2]), win, b)
        _, r, _ = ratios(g, win, b, ~inbox)
        if r is not None:
            vals.append(r[inbox])
    return np.quantile(np.concatenate(vals), QS)


def match(gray, alpha, win, box, ref):
    """Quantile-map the generated in-box pixels onto ref (edited in place). Returns (p99 before, after)."""
    wx, wy, side = win
    inbox = box_mask(alpha.shape, win, box)
    roi, r, level = ratios(gray, win, box, alpha < 0.05)
    if roi is None or inbox.sum() < 9:
        return None
    src = np.quantile(r[inbox], QS)
    mapped = np.interp(r, src, ref) * level
    w = alpha * inbox
    out = roi * (1 - w) + mapped * w
    gray[wy:wy + side, wx:wx + side] = np.clip(out, 0, 255).astype(np.uint8)
    return float(src[99]), float(ref[99])


def reference_p99(objects, window):
    """Median over real objects of each object's own in-box 99th-percentile ratio."""
    vals = []
    for g, b in objects:
        win = window(b, g.shape[1], g.shape[0])
        inbox = box_mask((win[2], win[2]), win, b)
        _, r, _ = ratios(g, win, b, ~inbox)
        if r is not None:
            vals.append(np.percentile(r[inbox], 99))
    return float(np.median(vals))


def highlight(gray, alpha, win, box, target_p99, max_gain=2.0):
    """Per-object highlight stretch: in ratio space, scale the part of each in-box pixel above the object's
    own median so that its 99th percentile reaches target_p99. Only brightens; shadows and the dark half of
    the object are untouched (the pooled `match` above over-darkened shadows). Returns (p99 before, gain)."""
    wx, wy, side = win
    inbox = box_mask(alpha.shape, win, box)
    roi, r, level = ratios(gray, win, box, alpha < 0.05)
    if roi is None or inbox.sum() < 9:
        return None
    med, p99 = np.median(r[inbox]), np.percentile(r[inbox], 99)
    if p99 <= med or p99 >= target_p99:
        return float(p99), 1.0
    k = min((target_p99 - med) / (p99 - med), max_gain)
    up = np.where(r > med, med + (r - med) * k, r) * level
    w = alpha * inbox
    out = roi * (1 - w) + up * w
    gray[wy:wy + side, wx:wx + side] = np.clip(out, 0, 255).astype(np.uint8)
    return float(p99), float(k)
