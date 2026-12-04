"""Snap roughly-clicked landmark positions to the centroid of the bright blob
(e.g. white tissue / marker) under the click. Useful to make calibration
clicks sub-pixel consistent between the camera image and the map."""
import numpy as np
import cv2


def refine_blob(img_bgr, approx, radius=170, delta=None):
    if delta is None:
        for d in (12, 9, 6):
            r, ok = refine_blob(img_bgr, approx, radius, d)
            if ok:
                return r, ok
        return r, ok
    x0, y0 = map(int, approx)
    h, w = img_bgr.shape[:2]
    xa, xb = max(0, x0 - radius), min(w, x0 + radius)
    ya, yb = max(0, y0 - radius), min(h, y0 + radius)
    win = img_bgr[ya:yb, xa:xb]
    lab = cv2.cvtColor(win, cv2.COLOR_BGR2LAB)
    L = lab[..., 0].astype(np.float32)
    # local background brightness (handles lighting gradients across the table)
    bg = cv2.medianBlur(lab[..., 0], 151).astype(np.float32)
    mask = ((L - bg) > delta).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lbl, stats, cents = cv2.connectedComponentsWithStats(mask)
    best, bd = None, 1e9
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 40:
            continue
        cx, cy = cents[i]
        d = np.hypot(cx + xa - x0, cy + ya - y0)
        # prefer large blobs close to the click
        score = d - 0.02 * stats[i, cv2.CC_STAT_AREA] ** 0.5 * 10
        if score < bd:
            best, bd = i, score
    if best is None or np.hypot(cents[best][0] + xa - x0, cents[best][1] + ya - y0) > radius * 0.8:
        return np.array([x0, y0], float), False
    return np.array([cents[best][0] + xa, cents[best][1] + ya]), True
