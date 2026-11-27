"""Camera-tilt geometry shared by synthetic data, training augmentation and robustness tests.

A parking camera is mounted above the plate and looks down at angle `pitch`; the vertical plate
is then foreshortened (height x cos(pitch)) and keystoned (the top edge is closer to the camera,
so it appears wider). `yaw` models a camera placed to the side of the lane.
"""
import math
import numpy as np, cv2


def tilt_homography(w, h, pitch_deg=0.0, yaw_deg=0.0, f_scale=1.5):
    """Homography that maps an upright w x h plate image to its appearance from a camera that looks
    down by `pitch_deg` and sideways by `yaw_deg` (pinhole camera, focal length f_scale * w).
    Returns (H, out_w, out_h)."""
    p, y = math.radians(pitch_deg), math.radians(yaw_deg)
    f = f_scale * w; z0 = f
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    pts = []
    for (u, v) in src:
        X, Y = u - w / 2, v - h / 2                       # plate-centred, Y down
        Yr, Zr = Y * math.cos(p), Y * math.sin(p)         # top (Y<0) moves toward the camera
        Xr, Zr2 = X * math.cos(y), Zr + X * math.sin(y)
        z = z0 + Zr2
        pts.append([f * Xr / z, f * Yr / z])
    pts = np.float32(pts); pts -= pts.min(0)
    out_w, out_h = int(math.ceil(pts[:, 0].max())) + 1, int(math.ceil(pts[:, 1].max())) + 1
    return cv2.getPerspectiveTransform(src, pts), out_w, out_h


def warp_tilt(img, pitch_deg=0.0, yaw_deg=0.0, f_scale=1.5, border=cv2.BORDER_REPLICATE):
    h, w = img.shape[:2]
    H, ow, oh = tilt_homography(w, h, pitch_deg, yaw_deg, f_scale)
    return cv2.warpPerspective(img, H, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=border)


def warp_scene_tilt(frame, box, pitch_deg=0.0, yaw_deg=0.0, f_scale=1.5):
    """Applies the plate-centred tilt homography to a whole scene so that a detector can be tested;
    returns (warped_frame, warped_box)."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box; cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    p, y = math.radians(pitch_deg), math.radians(yaw_deg); f = f_scale * w
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]]); dst = []
    for (u, v) in src:
        X, Y = u - cx, v - cy
        Yr, Zr = Y * math.cos(p), Y * math.sin(p)
        Xr, Zr2 = X * math.cos(y), Zr + X * math.sin(y)
        z = f + Zr2
        dst.append([cx + f * Xr / z, cy + f * Yr / z])
    M = cv2.getPerspectiveTransform(src, np.float32(dst))
    out = cv2.warpPerspective(frame, M, (w, h), borderMode=cv2.BORDER_CONSTANT)
    c = cv2.perspectiveTransform(np.float32([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]]), M)[0]
    return out, [float(c[:, 0].min()), float(c[:, 1].min()), float(c[:, 0].max()), float(c[:, 1].max())]
