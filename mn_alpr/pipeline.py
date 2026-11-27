"""End-to-end Mongolian ALPR pipeline (v2):
  YOLO11n plate detection -> enlarged crop -> layout split (single / two-line, ink-profile split row)
  -> grayscale CRNN+CTC recognition with grammar-constrained decoding (4 digits + ДК | 3 letters)
  -> (video) IoU tracking + confidence-weighted per-character voting.
"""
import time, os, math
import numpy as np, cv2, torch
from .crnn import load_crnn, preprocess
from . import plate_rules as PR
from . import decode as D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TWO_LINE_AR = 1.8
PAD_X, PAD_Y = 0.08, 0.15        # crop margin (fraction of box width / height); v1 used 0.03 / 0.06


def auto_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


SPLIT_PRIOR = 0.52                # digit/letter boundary at ~52% of the plate height (two-line plates)


def find_split_row(crop, plate_y=None):
    """Row separating the digit line from the letter line of a two-line plate.
    The search is centred on a prior taken from the plate box (`plate_y` = (top, bottom) of the plate
    inside the crop; boundary at SPLIT_PRIOR of the plate height, +-15%) and refined by the ink-profile
    minimum. Without a box the middle 35-65% of the crop is searched. Works for dark-on-light and
    light-on-dark (diplomatic / blue) plates."""
    h = crop.shape[0]
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    g = cv2.resize(g, (max(16, int(g.shape[1] * 64 / max(1, h))), 64))
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if (b > 0).mean() > 0.5:                      # text is the minority class
        b = 255 - b
    w = b.shape[1]
    prof = (b[:, int(0.1 * w):int(0.9 * w)] > 0).mean(1)
    prof = np.convolve(prof, np.ones(5) / 5, mode="same")
    if plate_y is not None:
        t, b = plate_y; ph = b - t; c = t + SPLIT_PRIOR * ph
        lo, hi = int(max(0, c - 0.15 * ph) / h * 64), int(min(h, c + 0.15 * ph) / h * 64)
    else:
        lo, hi = int(0.35 * 64), int(0.65 * 64)
    hi = max(hi, lo + 1)
    r = lo + int(np.argmin(prof[lo:hi]))
    return int(round(r / 64 * h))


def estimate_roll(crop, max_angle=60):
    """In-plane rotation (deg) of the plate: length-weighted median angle of long Hough line segments
    (plate borders, character baselines, bumper). Returns (angle, n_segments)."""
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    h, w = g.shape[:2]
    if min(h, w) < 12: return 0.0, 0
    e = cv2.Canny(cv2.GaussianBlur(g, (3, 3), 0), 50, 150)
    L = cv2.HoughLinesP(e, 1, np.pi / 180, threshold=max(20, int(0.15 * w)), minLineLength=int(0.25 * max(w, h)), maxLineGap=int(0.05 * w) + 2)
    if L is None: return 0.0, 0
    angs, wts = [], []
    for x1, y1, x2, y2 in np.asarray(L).reshape(-1, 4):
        a = math.degrees(math.atan2(y2 - y1, x2 - x1))
        a = a - 180 if a > 90 else (a + 180 if a < -90 else a)
        if abs(a) <= max_angle: angs.append(a); wts.append(math.hypot(x2 - x1, y2 - y1))
    if len(angs) < 2: return 0.0, len(angs)
    o = np.argsort(angs); a = np.array(angs)[o]; c = np.cumsum(np.array(wts)[o])
    return float(a[np.searchsorted(c, c[-1] / 2)]), len(angs)


class Recognizer:
    def __init__(self, weights, device=None, fp16=True, gray=None, decoder="constrained", split_mode="prior"):
        device = device or auto_device()
        self.split_mode = split_mode          # "prior" (v3: box prior + ink profile), "profile" (v2), "fixed" (v1: 55% / 55%)
        self.device = device
        self.model, self.cfg = load_crnn(weights, device)
        self.gray = self.cfg["gray"] if gray is None else gray
        self.decoder = decoder
        self.fp16 = fp16 and device == "cuda"
        if self.fp16: self.model.half()

    @torch.no_grad()
    def probs(self, crops):
        x = torch.stack([preprocess(c, gray=self.gray) for c in crops]).to(self.device)
        if self.fp16: x = x.half()
        return self.model(x).float().softmax(-1).cpu().numpy()

    def read_lines(self, crops, kinds):
        """Returns list of (text, conf, complete) for each crop, decoded under its line kind."""
        if not crops: return []
        P = self.probs(crops); out = []
        for p, kind in zip(P, kinds):
            if self.decoder == "greedy":
                t = PR.normalize(D.greedy(p)); comp = PR.is_complete(t, kind)
            else:
                t, comp, _ = D.constrained_beam(p, kind)
            cc = D.char_confidences(p, t)
            out.append((t, float(np.mean(cc)) if cc else 0.0, comp))
        return out

    def read_plate(self, crop, layout=None, plate_y=None, plate_ar=None):
        """Returns (text, conf, layout). Two-line plates are split into digit row / letter row.
        `plate_y` (top, bottom of the plate inside the crop) and `plate_ar` (plate box w/h) come from
        the detector box; without them the crop itself is used."""
        h, w = crop.shape[:2]
        if layout is None:
            ar = plate_ar if plate_ar is not None else w / max(1, h)
            layout = "two-line" if ar < TWO_LINE_AR else "single-line"
        if layout == "two-line":
            if self.split_mode == "fixed":
                top, bot = crop[: int(h * 0.55)], crop[int(h * 0.45):]
            else:
                r = find_split_row(crop, plate_y if self.split_mode == "prior" else None); ov = int(0.05 * h)
                top, bot = crop[:min(h, r + ov)], crop[max(0, r - ov):]
            (t1, c1, _), (t2, c2, _) = self.read_lines([top, bot], ["digits", "letters"])
            return PR.normalize(t1 + t2), float(min(c1, c2)), layout
        (t, c, _), = self.read_lines([crop], ["full"])
        return PR.normalize(t), float(c), layout


class PlateTrack:
    """Accumulates per-position character votes for one physical plate across frames."""
    def __init__(self, tid, box):
        self.id = tid; self.box = box; self.votes = {}; self.n = 0; self.missed = 0; self.history = []
        self.best_crop, self.best_conf = None, -1.0
        self.t_first = self.t_last = time.time()

    def add(self, text, conf, box, crop=None):
        self.box = box; self.n += 1; self.missed = 0; self.history.append((text, conf)); self.t_last = time.time()
        if crop is not None and conf > self.best_conf:
            self.best_crop, self.best_conf = crop.copy(), conf
        if not text: return
        w = conf * (0.5 + PR.plausibility(text))  # confidence x grammar prior
        self.votes.setdefault(len(text), [dict() for _ in range(len(text))])
        for i, ch in enumerate(text):
            self.votes[len(text)][i][ch] = self.votes[len(text)][i].get(ch, 0.0) + w

    def consensus(self):
        if not self.votes: return "", 0.0, 0
        L = max(self.votes, key=lambda l: sum(sum(d.values()) for d in self.votes[l]))
        chars, margins = [], []
        for d in self.votes[L]:
            items = sorted(d.items(), key=lambda kv: -kv[1]); tot = sum(d.values())
            chars.append(items[0][0]); margins.append(items[0][1] / tot if tot > 0 else 0)
        return "".join(chars), float(np.mean(margins)), self.n

    def char_margins(self):
        """Per-position vote share of the winning character (min is used by the gate rule)."""
        if not self.votes: return []
        L = max(self.votes, key=lambda l: sum(sum(d.values()) for d in self.votes[l]))
        return [max(d.values()) / sum(d.values()) if d and sum(d.values()) > 0 else 0.0 for d in self.votes[L]]

    def agreement(self):
        text = self.consensus()[0]
        return sum(h[0] == text for h in self.history) / max(1, len(self.history))


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-6)


def crop_plate(frame, box, pad_x=PAD_X, pad_y=PAD_Y, return_y=False):
    H, W = frame.shape[:2]; x1, y1, x2, y2 = box
    mw, mh = pad_x * (x2 - x1), pad_y * (y2 - y1)
    Y1 = max(0, int(y1 - mh)); c = frame[Y1:min(H, int(y2 + mh)), max(0, int(x1 - mw)):min(W, int(x2 + mw))]
    return (c, (y1 - Y1, y2 - Y1)) if return_y else c


class ALPR:
    def __init__(self, det_weights="models/plate_det_yolo11n.pt", rec_weights="models/plate_rec_crnn.pt", device=None,
                 imgsz=640, conf=0.4, pad_x=PAD_X, pad_y=PAD_Y, gray=None, decoder="constrained", split_mode="prior",
                 deskew=True, deskew_min=7.0):
        from ultralytics import YOLO
        device = device or auto_device()
        if not os.path.isabs(det_weights): det_weights = os.path.join(ROOT, det_weights)
        if not os.path.isabs(rec_weights): rec_weights = os.path.join(ROOT, rec_weights)
        self.det = YOLO(det_weights); self.rec = Recognizer(rec_weights, device, gray=gray, decoder=decoder, split_mode=split_mode)
        self.imgsz, self.conf, self.device, self.pad_x, self.pad_y = imgsz, conf, device, pad_x, pad_y
        self.deskew, self.deskew_min = deskew, deskew_min
        self.half = device == "cuda"   # FP16 only on GPU; CPU laptops run in FP32
        self.tracks, self.finished, self.next_id = [], [], 1
        self.det.predict(np.zeros((imgsz, imgsz, 3), np.uint8), imgsz=imgsz, device=device, half=self.half, verbose=False)  # warm-up
        self.det.predict(np.zeros((320, 320, 3), np.uint8), imgsz=320, device=device, half=self.half, verbose=False)        # deskew path

    def detect(self, frame):
        r = self.det.predict(frame, imgsz=self.imgsz, conf=self.conf, device=self.device, half=self.half, verbose=False)[0]
        return [([float(v) for v in b], float(c)) for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]

    def _deskew(self, frame, box, angle):
        """Rotates a local region around the plate by -roll and re-detects the (now horizontal) plate
        there. Returns (region, box_in_region) or None."""
        x1, y1, x2, y2 = box; bw, bh = x2 - x1, y2 - y1; H, W = frame.shape[:2]
        s = 0.5 * max(bw, bh)
        X1, Y1, X2, Y2 = int(max(0, x1 - s)), int(max(0, y1 - s)), int(min(W, x2 + s)), int(min(H, y2 + s))
        reg = frame[Y1:Y2, X1:X2]
        if reg.size == 0: return None
        M = cv2.getRotationMatrix2D(((x1 + x2) / 2 - X1, (y1 + y2) / 2 - Y1), angle, 1.0)
        rot = cv2.warpAffine(reg, M, (reg.shape[1], reg.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        r = self.det.predict(rot, imgsz=320, conf=0.2, device=self.device, half=self.half, verbose=False)[0]
        if len(r.boxes) == 0: return None
        cx, cy = rot.shape[1] / 2, rot.shape[0] / 2
        bx = r.boxes.xyxy.cpu().numpy(); cf = r.boxes.conf.cpu().numpy()
        k = int(np.argmax(cf - 1e-3 * np.hypot((bx[:, 0] + bx[:, 2]) / 2 - cx, (bx[:, 1] + bx[:, 3]) / 2 - cy)))
        return rot, [float(v) for v in bx[k]]

    def read_box(self, frame, box):
        """Reads one detected plate. If the upright reading is not a confident valid plate and the crop
        looks rotated, the plate is deskewed (rotate + re-detect) and the better of the two readings
        (valid first, then confidence) is kept - so deskewing can never hurt an upright plate."""
        crop, py = crop_plate(frame, box, self.pad_x, self.pad_y, return_y=True)
        if crop.size == 0: return None
        ar = (box[2] - box[0]) / max(1e-6, box[3] - box[1])
        text, rc, layout = self.rec.read_plate(crop, plate_y=py, plate_ar=ar); angle = 0.0
        if self.deskew and not (PR.is_valid(text) and rc >= 0.9):
            a, _ = estimate_roll(crop)
            if abs(a) >= self.deskew_min:
                d = self._deskew(frame, box, a)
                if d is not None:
                    reg, rb = d; c2, py2 = crop_plate(reg, rb, self.pad_x, self.pad_y, return_y=True)
                    if c2.size:
                        t2, r2, l2 = self.rec.read_plate(c2, plate_y=py2, plate_ar=(rb[2] - rb[0]) / max(1e-6, rb[3] - rb[1]))
                        if (PR.is_valid(t2), r2) > (PR.is_valid(text), rc):
                            crop, text, rc, layout, angle = c2, t2, r2, l2, a
        return crop, text, rc, layout, angle

    def process_frame(self, frame, track=False):
        """Returns list of dicts: box, det_conf, text, rec_conf, layout, valid, region, (track info)."""
        t0 = time.perf_counter(); dets = self.detect(frame); t1 = time.perf_counter()
        results = []
        for box, dc in dets:
            rb = self.read_box(frame, box)
            if rb is None: continue
            crop, text, rc, layout, angle = rb
            results.append({"box": box, "det_conf": dc, "text": text, "rec_conf": rc, "layout": layout, "crop": crop, "roll": angle,
                            "valid": PR.is_valid(text), "region": PR.region_of(text), "pretty": PR.pretty(text),
                            "diplomatic": PR.is_diplomatic(text)})
        t2 = time.perf_counter()
        if track: self._update_tracks(results)
        tm = {"t_det_ms": (t1 - t0) * 1e3, "t_rec_ms": (t2 - t1) * 1e3, "t_total_ms": (time.perf_counter() - t0) * 1e3}
        for r in results: r.update(tm)
        return results, tm

    def _update_tracks(self, results, iou_thr=0.3, max_missed=15):
        for t in self.tracks: t.missed += 1
        for r in results:
            best, bi = None, iou_thr
            for t in self.tracks:
                v = iou(t.box, r["box"])
                if v > bi: best, bi = t, v
            if best is None:
                best = PlateTrack(self.next_id, r["box"]); self.next_id += 1; self.tracks.append(best)
            best.add(r["text"], r["rec_conf"], r["box"], r.get("crop"))
            text, margin, n = best.consensus()
            cm = best.char_margins()
            r.update({"track_id": best.id, "voted": text, "voted_pretty": PR.pretty(text), "vote_margin": margin,
                      "vote_min_margin": min(cm) if cm else 0.0, "n_frames": n, "voted_valid": PR.is_valid(text)})
        self.finished += [t for t in self.tracks if t.missed > max_missed]
        self.tracks = [t for t in self.tracks if t.missed <= max_missed]

    def reset_tracks(self): self.tracks = []; self.finished = []; self.next_id = 1

    def all_tracks(self): return self.finished + self.tracks


_FONT_CACHE = {}


def _font(size):
    from PIL import ImageFont
    if size not in _FONT_CACHE:
        for f in (os.path.join(ROOT, "assets/fonts/DejaVuSans-Bold.ttf"), "DejaVuSans-Bold.ttf", "arial.ttf"):
            try:
                _FONT_CACHE[size] = ImageFont.truetype(f, size); break
            except OSError:
                continue
        else:
            _FONT_CACHE[size] = ImageFont.load_default()
    return _FONT_CACHE[size]


def draw(frame, results, use_voted=True):
    """Draws boxes and Cyrillic labels (PIL; cv2.putText cannot render Cyrillic)."""
    from PIL import Image, ImageDraw
    out = frame.copy()
    H = out.shape[0]; fs = max(14, int(H / 40))
    for r in results:
        x1, y1, x2, y2 = [int(v) for v in r["box"]]
        ok = r.get("voted_valid") if use_voted and r.get("voted") else r["valid"]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0) if ok else (0, 140, 255), max(2, H // 400))
    pil = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(pil); f = _font(fs)
    for r in results:
        x1, y1 = int(r["box"][0]), int(r["box"][1])
        txt = r.get("voted_pretty") if use_voted and r.get("voted") else r["pretty"]
        ok = r.get("voted_valid") if use_voted and r.get("voted") else r["valid"]
        label = f"{txt}  {r['rec_conf']:.2f}" + (f"  n={r['n_frames']}" if "n_frames" in r else "")
        l, t, rr, b = d.textbbox((0, 0), label, font=f); tw, th = rr - l, b - t
        yy = max(0, y1 - th - 8)
        d.rectangle([x1, yy, x1 + tw + 8, yy + th + 8], fill=(0, 200, 0) if ok else (255, 140, 0))
        d.text((x1 + 4, yy + 2), label, font=f, fill=(0, 0, 0))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
