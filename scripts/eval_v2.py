"""Full evaluation of the v2 system (and the v1 baseline) -> runs/eval_v2/*.json

Sections (select with --only):
  rec      : crop-level recognition, MLUB test (1,007) + GitHub test (19), all models x decoders
  dk       : diplomatic (ДК) plates: synthetic held-out set + ДК plates pasted into real scenes
  tilt     : camera looking down / sideways: crop-level (MLUB) and scene-level end-to-end (GitHub)
  margin   : crop-margin sweep end-to-end + character coverage of detector boxes (CV out-of-fold)
  video    : 3 street videos with manual ground truth: frame / voted / gate-decision accuracy
  e2e      : single-frame end-to-end on GitHub test scenes
  latency  : GPU and CPU per-frame latency of the v2 pipeline
"""
import os, sys, json, random, argparse, time, glob
import numpy as np, cv2, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from mn_alpr.pipeline import ALPR, Recognizer, PlateTrack, iou, crop_plate, PAD_X, PAD_Y
from mn_alpr.geometry import warp_tilt, warp_scene_tilt
from mn_alpr import plate_rules as PR
from mn_alpr.metrics import levenshtein
import train_rec_v2 as T

ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*", default=None); ap.add_argument("--out", default="runs/eval_v2")
args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
RUN = lambda s: args.only is None or s in args.only
V1 = "runs/models_v1/plate_rec_crnn_v1.pt"; DET = "models/plate_det_yolo11n.pt"
CFG = {
    "v1":        dict(w=V1, gray=False, decoder="greedy", split="fixed", pad=(0.03, 0.06), native=True, deskew=False),
    "v2_color":  dict(w="runs/rec_v2/color/best.pt", gray=False, decoder="constrained", split="profile", pad=(PAD_X, PAD_Y), deskew=False),
    "v2_notilt": dict(w="runs/rec_v2/notilt/best.pt", gray=True, decoder="constrained", split="profile", pad=(PAD_X, PAD_Y), deskew=False),
    "v2_greedy": dict(w="runs/rec_v2/full/best.pt", gray=True, decoder="greedy", split="profile", pad=(PAD_X, PAD_Y), deskew=False),
    "v2":        dict(w="runs/rec_v2/full/best.pt", gray=True, decoder="constrained", split="profile", pad=(PAD_X, PAD_Y), deskew=False),
    "v3_nodeskew": dict(w="runs/rec_v3/full/best.pt", gray=True, decoder="constrained", split="prior", pad=(PAD_X, PAD_Y), deskew=False),
    "v3":        dict(w="runs/rec_v3/full/best.pt", gray=True, decoder="constrained", split="prior", pad=(PAD_X, PAD_Y), deskew=True),
}
def make_alpr(n, dev="cuda"):
    c = CFG[n]
    return ALPR(DET, c["w"], dev, pad_x=c["pad"][0], pad_y=c["pad"][1], gray=c["gray"], decoder=c["decoder"], split_mode=c["split"], deskew=c["deskew"])
L = lambda n: json.load(open(f"data/rec/v2/{n}.json", encoding="utf-8"))
REC = {}
def rec(name):
    if name not in REC:
        c = CFG[name]; REC[name] = Recognizer(c["w"], "cuda", gray=c["gray"], decoder=c["decoder"], split_mode=c["split"])
    return REC[name]
def save(name, obj): json.dump(obj, open(f"{args.out}/{name}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("saved", name, flush=True)
def acc(rows): return sum(r["pred"] == r["gt"] for r in rows) / max(1, len(rows))
def cer(rows): return sum(levenshtein(r["pred"], r["gt"]) for r in rows) / max(1, sum(len(r["gt"]) for r in rows))


def read_record(name, p, pitch=0.0, yaw=0.0):
    """Crop-level read of a plate record under model config `name` (GT layout given)."""
    c = CFG[name]; layout = "two-line" if p["two_line"] else "single-line"
    if c.get("native") and not p["ctx"]:                     # v1 native MLUB path: the stretched crop itself
        img = cv2.imread(p["path"])
        if pitch or yaw: img = warp_tilt(img, pitch, yaw, 1.5)
        return rec(name).read_plate(img, layout)[0]
    img, py = T.plate_crop(p, False, False, c["pad"], pitch, yaw, return_y=True)
    return rec(name).read_plate(img, layout, plate_y=py)[0]


# ------------------------------------------------------------------------------------------ rec
if RUN("rec"):
    out = {}
    for split, plates in (("mlub_test", L("mlub_test")), ("mlub_val", L("mlub_val")), ("github_test", L("github_test"))):
        for name in CFG:
            rows = [{"id": p["id"], "gt": p["text"], "pred": read_record(name, p), "two_line": p["two_line"]} for p in plates]
            r1 = [r for r in rows if not r["two_line"]]; r2 = [r for r in rows if r["two_line"]]
            out[f"{split}/{name}"] = {"n": len(rows), "acc": acc(rows), "cer": cer(rows), "acc_single": acc(r1), "n_single": len(r1), "acc_two": acc(r2), "n_two": len(r2),
                                      "valid_rate": sum(PR.is_valid(r["pred"]) for r in rows) / len(rows)}
            print(split, name, {k: round(v, 4) if isinstance(v, float) else v for k, v in out[f"{split}/{name}"].items()}, flush=True)
            if name in ("v2", "v3") and split == "mlub_test": save(f"rec_rows_{name}_mlub_test", rows)
            if name == "v1" and split == "mlub_test": save("rec_rows_v1_mlub_test", rows)
    save("rec", out)

# ------------------------------------------------------------------------------------------ dk
if RUN("dk"):
    import synth_plates as SP
    SP.P_TILT = 0.3; random.seed(999); np.random.seed(999)
    items = []
    for i in range(800):
        digits = "".join(random.choice("0123456789") for _ in range(4))
        letters = SP.DIPLOMATIC if i < 400 else SP.rand_text()[1]
        fp = random.choice(SP.FONT_FILES)
        if random.random() < 0.7:
            items.append({"gt": digits + letters, "lines": [(SP.augment(SP.render_single(digits, letters, fp)), "full")], "dk": letters == "ДК"})
        else:
            im, top, bot = SP.render_two_line(digits, letters, fp)
            items.append({"gt": digits + letters, "lines": [(SP.augment(im.crop(top)), "digits"), (SP.augment(im.crop(bot)), "letters")], "dk": letters == "ДК"})
    res = {}
    for name in CFG:
        r = rec(name); rows = []
        for it in items:
            outs = r.read_lines([l[0] for l in it["lines"]], [l[1] for l in it["lines"]])
            rows.append({"gt": it["gt"], "pred": PR.normalize("".join(o[0] for o in outs)), "dk": it["dk"]})
        dk = [x for x in rows if x["dk"]]; st = [x for x in rows if not x["dk"]]
        res[name] = {"dk_acc": acc(dk), "std_acc": acc(st), "n_dk": len(dk), "n_std": len(st),
                     "dk_pred_valid_dk": sum(PR.is_diplomatic(x["pred"]) for x in dk) / len(dk),
                     "std_pred_as_dk": sum(PR.is_diplomatic(x["pred"]) for x in st) / len(st)}
        print("DK synth", name, res[name], flush=True)
    # ДК plates pasted into real GitHub test scenes (single-line plates)
    gh = [m for m in json.load(open("data/rec/real_github/meta.json", encoding="utf-8")) if m["split"] == "val" and not m["two_line"]]
    random.seed(7); scene = {}; examples = []
    alprs = {n: make_alpr(n) for n in ("v1", "v2", "v3")}
    for name, a in alprs.items():
        rows = []
        for m in gh:
            img = cv2.imread(f"data/raw/github_alpr/{m['image']}.jpg"); x1, y1, x2, y2 = m["box"]
            pl = SP.render_single(m["text"][:4], "ДК", SP.FONT_FILES[1]); pl = cv2.resize(np.array(pl)[:, :, ::-1], (x2 - x1, y2 - y1), interpolation=cv2.INTER_AREA)
            img[y1:y2, x1:x2] = pl; img = cv2.GaussianBlur(img, (3, 3), 0)
            res_, _ = a.process_frame(img); match = max(res_, key=lambda r: iou(r["box"], m["box"]), default=None)
            pred = match["text"] if match and iou(match["box"], m["box"]) >= 0.5 else ""
            rows.append({"gt": m["text"][:4] + "ДК", "pred": pred, "detected": bool(pred)})
            if name == "v3" and len(examples) < 4: examples.append((img[max(0, y1 - 150):y2 + 150, max(0, x1 - 300):x2 + 300].copy(), pred))
        scene[name] = {"n": len(rows), "detected": sum(r["detected"] for r in rows), "acc": acc(rows), "rows": rows}
        print("DK scene", name, {k: v for k, v in scene[name].items() if k != "rows"}, flush=True)
    tiles = [cv2.resize(e[0], (480, 220)) for e in examples]
    for t, e in zip(tiles, examples): cv2.putText(t, "pred: " + PR.pretty(e[1]).replace("ДК", "DK"), (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    if tiles: cv2.imwrite(f"{args.out}/dk_scene_examples.jpg", np.hstack(tiles))
    save("dk", {"synthetic": res, "scene": scene})

# ------------------------------------------------------------------------------------------ tilt
if RUN("tilt"):
    random.seed(3); sub = random.sample(L("mlub_test"), 300); out = {"pitch": {}, "yaw": {}}
    models = ["v1", "v2_color", "v2_notilt", "v2", "v3"]
    for axis, angles in (("pitch", [0, 10, 20, 30, 40, 50, 60, 70]), ("yaw", [0, 15, 30, 45, 60])):
        for name in models:
            out[axis][name] = {}
            for ang in angles:
                rows = [{"gt": p["text"], "pred": read_record(name, p, ang if axis == "pitch" else 0, ang if axis == "yaw" else 0)} for p in sub]
                out[axis][name][ang] = acc(rows)
            print("tilt crop", axis, name, {k: round(v, 3) for k, v in out[axis][name].items()}, flush=True)
    # scene-level, end to end (detector + recogniser), GitHub test scenes
    gh = [m for m in json.load(open("data/rec/real_github/meta.json", encoding="utf-8")) if m["split"] == "val"]
    alprs = {n: make_alpr(n) for n in ("v1", "v2", "v3")}
    out["scene"] = {}; ex = []
    for name, a in alprs.items():
        out["scene"][name] = {}
        for ang in (0, 15, 30, 45, 60):
            det = ok = 0
            for m in gh:
                img = cv2.imread(f"data/raw/github_alpr/{m['image']}.jpg")
                w_img, w_box = warp_scene_tilt(img, m["box"], ang, 0, 1.5)
                res_, _ = a.process_frame(w_img); match = max(res_, key=lambda r: iou(r["box"], w_box), default=None)
                if match is not None and iou(match["box"], w_box) >= 0.3:
                    det += 1; ok += match["text"] == m["text"]
                if name == "v3" and m["image"] == gh[3]["image"]:
                    x1, y1, x2, y2 = [int(v) for v in w_box]; ex.append(cv2.resize(w_img[max(0, y1 - 250):y2 + 250, max(0, x1 - 350):x2 + 350], (360, 260)))
            out["scene"][name][ang] = {"det_recall": det / len(gh), "acc": ok / len(gh)}
        print("tilt scene", name, out["scene"][name], flush=True)
    if ex: cv2.imwrite(f"{args.out}/tilt_scene_examples.jpg", np.hstack(ex[:5]))
    save("tilt", out)

# ------------------------------------------------------------------------------------------ roll
if RUN("roll"):
    gh = [m for m in json.load(open("data/rec/real_github/meta.json", encoding="utf-8")) if m["split"] == "val"]
    out = {}; ex = []
    for name in ("v1", "v2", "v3"):
        a = make_alpr(name); out[name] = {}
        for ang in (0, 10, 20, 30, 40, 45):
            det = ok = 0
            for m in gh:
                img = cv2.imread(f"data/raw/github_alpr/{m['image']}.jpg"); x1, y1, x2, y2 = m["box"]; cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0); w_img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT)
                c = cv2.transform(np.float32([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]]), M)[0]; w_box = [c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()]
                res_, _ = a.process_frame(w_img); match = max(res_, key=lambda r: iou(r["box"], w_box), default=None)
                if match is not None and iou(match["box"], w_box) >= 0.3:
                    det += 1; ok += match["text"] == m["text"]
                if name == "v3" and m["image"] == gh[3]["image"]:
                    X1, Y1, X2, Y2 = [int(v) for v in w_box]; ex.append(cv2.resize(w_img[max(0, Y1 - 200):Y2 + 200, max(0, X1 - 300):X2 + 300], (360, 260)))
            out[name][ang] = {"det_recall": det / len(gh), "acc": ok / len(gh)}
        print("roll scene", name, out[name], flush=True)
    if ex: cv2.imwrite(f"{args.out}/roll_scene_examples.jpg", np.hstack(ex[:6]))
    save("roll", out)

# ------------------------------------------------------------------------------------------ margin
if RUN("margin"):
    gh = [m for m in json.load(open("data/rec/real_github/meta.json", encoding="utf-8")) if m["split"] == "val"]
    a = make_alpr("v3"); pads = [(0.0, 0.0), (0.03, 0.06), (0.05, 0.10), (0.08, 0.15), (0.12, 0.25), (0.18, 0.35)]
    sweep = {}
    for px, py in pads:
        a.pad_x, a.pad_y = px, py; ok = 0
        for m in gh:
            img = cv2.imread(f"data/raw/github_alpr/{m['image']}.jpg"); res_, _ = a.process_frame(img)
            match = max(res_, key=lambda r: iou(r["box"], m["box"]), default=None)
            ok += bool(match is not None and iou(match["box"], m["box"]) >= 0.5 and match["text"] == m["text"])
        sweep[f"{px:.2f},{py:.2f}"] = ok / len(gh); print("margin e2e v2", px, py, ok / len(gh), flush=True)
    # character coverage with out-of-fold detector boxes (all 68 images, 5-fold CV)
    oof = json.load(open("runs/det_cv/oof_predictions.json", encoding="utf-8")); cov = {f"{px:.2f},{py:.2f}": [0, 0] for px, py in pads}; tight = []
    for stem, d in oof.items():
        for g in d["gt"]:
            preds = [p for p in d["pred"] if p[4] >= 0.4]
            best = max(preds, key=lambda p: iou(p[:4], g["box"]), default=None)
            if best is None or iou(best[:4], g["box"]) < 0.5: continue
            x1, y1, x2, y2 = best[:4]; bw, bh = x2 - x1, y2 - y1; gx1, gy1, gx2, gy2 = g["box"]
            tight.append({"left": (gx1 - x1) / bw, "right": (x2 - gx2) / bw, "top": (gy1 - y1) / bh, "bottom": (y2 - gy2) / bh})
            for px, py in pads:
                X1, Y1, X2, Y2 = x1 - px * bw, y1 - py * bh, x2 + px * bw, y2 + py * bh
                inside = all(c[0] >= X1 - 1 and c[1] >= Y1 - 1 and c[2] <= X2 + 1 and c[3] <= Y2 + 1 for c in g["chars"])
                k = f"{px:.2f},{py:.2f}"; cov[k][0] += inside; cov[k][1] += 1
    coverage = {k: v[0] / max(1, v[1]) for k, v in cov.items()}; print("coverage", coverage, "n", list(cov.values())[0][1], flush=True)
    save("margin", {"e2e_v2": sweep, "coverage_oof": coverage, "n_plates_oof": list(cov.values())[0][1], "box_offsets": tight})

# ------------------------------------------------------------------------------------------ e2e
if RUN("e2e"):
    gh = [m for m in json.load(open("data/rec/real_github/meta.json", encoding="utf-8")) if m["split"] == "val"]
    out = {}
    for name in ("v1", "v2_color", "v2_notilt", "v2_greedy", "v2", "v3_nodeskew", "v3"):
        a = make_alpr(name); rows = []
        for m in gh:
            img = cv2.imread(f"data/raw/github_alpr/{m['image']}.jpg"); res_, _ = a.process_frame(img)
            match = max(res_, key=lambda r: iou(r["box"], m["box"]), default=None)
            det = match is not None and iou(match["box"], m["box"]) >= 0.5
            rows.append({"image": m["image"], "gt": m["text"], "pred": match["text"] if det else "", "detected": det, "conf": match["rec_conf"] if det else 0})
        out[name] = {"n": len(rows), "acc": acc(rows), "cer": cer(rows), "det_recall": sum(r["detected"] for r in rows) / len(rows), "rows": rows}
        print("e2e", name, {k: v for k, v in out[name].items() if k != "rows"}, flush=True)
    save("e2e", out)

# ------------------------------------------------------------------------------------------ video
if RUN("video"):
    GT = json.load(open("eval/video_gt.json", encoding="utf-8")); out = {}
    for name in ("v1", "v2", "v3_nodeskew", "v3"):
        a = make_alpr(name)
        tracks_all = {}
        for vid in ("test_video1", "test_video2", "test_video3"):
            a.reset_tracks(); cap = cv2.VideoCapture(f"data/videos/{vid}.mp4"); i = 0
            while True:
                ok, fr = cap.read()
                if not ok: break
                if i % 2 == 0: a.process_frame(fr, track=True)
                i += 1
            for t in a.all_tracks():
                tracks_all[f"{vid}:{t.id}"] = {"history": t.history, "n": t.n}
        rows = []
        for vid, g in GT.items():
            if vid.startswith("_"): continue
            for tid, gt in g.items():
                if gt is None: continue
                t = tracks_all.get(f"{vid}:{tid}")
                if t is None: rows.append({"track": f"{vid}:{tid}", "gt": gt, "missing": True}); continue
                h = t["history"]; frames_ok = sum(x[0] == gt for x in h)
                def voted(k):
                    pt = PlateTrack(0, [0, 0, 1, 1])
                    for x in h[:k]: pt.add(x[0], x[1], [0, 0, 1, 1])
                    return pt.consensus()
                v_end = voted(len(h)); pt = PlateTrack(0, [0, 0, 1, 1])
                for x in h: pt.add(x[0], x[1], [0, 0, 1, 1])
                cm = pt.char_margins()
                rows.append({"track": f"{vid}:{tid}", "gt": gt, "n": len(h), "frame_acc": frames_ok / len(h), "first": h[0][0],
                             "voted": {k: voted(k)[0] == gt for k in (1, 3, 5, 9)}, "voted_end": v_end[0], "margin_end": v_end[1],
                             "min_margin_end": min(cm) if cm else 0.0, "agreement": pt.agreement(), "history": [x[0] for x in h]})
        valid = [r for r in rows if not r.get("missing")]
        gate = {}; gates = {}
        for rule, key in (("mean_margin", "margin_end"), ("min_margin", "min_margin_end"), ("agreement", "agreement")):
            gates[rule] = {}
            for thr in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
                opened = [r for r in valid if r["n"] >= 3 and PR.is_valid(r["voted_end"]) and r[key] >= thr]
                gates[rule][thr] = {"opened": len(opened), "correct_open": sum(r["voted_end"] == r["gt"] for r in opened), "wrong_open": sum(r["voted_end"] != r["gt"] for r in opened), "operator": len(valid) - len(opened)}
        gate = gates["mean_margin"]
        per_video = {}
        for vid in ("test_video1", "test_video2", "test_video3"):
            rv = [r for r in valid if r["track"].startswith(vid)]
            per_video[vid] = {"n_tracks": len(rv), "frame_acc": float(np.mean([r["frame_acc"] for r in rv])), "voted_end": sum(r["voted_end"] == r["gt"] for r in rv) / len(rv)}
        out[name] = {"n_tracks": len(valid), "n_frames": sum(r["n"] for r in valid), "frame_acc": sum(r["frame_acc"] * r["n"] for r in valid) / sum(r["n"] for r in valid),
                     "track_mean_frame_acc": float(np.mean([r["frame_acc"] for r in valid])), "first_frame_acc": sum(r["first"] == r["gt"] for r in valid) / len(valid),
                     "voted_k": {k: sum(r["voted"][k] for r in valid) / len(valid) for k in (1, 3, 5, 9)},
                     "voted_end": sum(r["voted_end"] == r["gt"] for r in valid) / len(valid), "gate": gate, "gates": gates, "per_video": per_video, "rows": rows,
                     "unlabelled_tracks": len(tracks_all) - len(valid)}
        print("video", name, {k: v for k, v in out[name].items() if k not in ("rows", "gate")}, "\n  gate", gate, flush=True)
    save("video", out)

# ------------------------------------------------------------------------------------------ latency
if RUN("latency"):
    imgs = [cv2.imread(f) for f in sorted(glob.glob("data/raw/github_alpr/*.jpg"))[:30]]; out = {}
    for dev in ("cuda", "cpu"):
        a = make_alpr("v3", dev)
        for f in imgs[:5]: a.process_frame(f)
        lat, comp = [], []
        for _ in range(3 if dev == "cuda" else 1):
            for f in imgs:
                if dev == "cuda": torch.cuda.synchronize()
                t0 = time.perf_counter(); _, tm = a.process_frame(f)
                if dev == "cuda": torch.cuda.synchronize()
                lat.append((time.perf_counter() - t0) * 1e3); comp.append(tm)
        out[dev] = {"n": len(lat), "mean_ms": float(np.mean(lat)), "median_ms": float(np.median(lat)), "p95_ms": float(np.percentile(lat, 95)), "max_ms": float(np.max(lat)),
                    "det_ms": float(np.mean([c["t_det_ms"] for c in comp])), "rec_ms": float(np.mean([c["t_rec_ms"] for c in comp]))}
        print("latency", dev, out[dev], flush=True)
    out["cpu_threads"] = torch.get_num_threads(); out["gpu"] = torch.cuda.get_device_name(0)
    save("latency", out)
print("EVAL DONE")
