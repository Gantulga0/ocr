"""5-fold cross-validation of the Mongolian fine-tuning stage (stage B) of the YOLO11n detector.

All 68 GitHub images are grouped by plate string (same car never in two folds). For each fold the
stage-A weights (trained only on the generic HF set, never on GitHub images) are fine-tuned for a
fixed number of epochs on 2,000 generic images + the other folds' Mongolian images (x15), and the
LAST weights are evaluated on the held-out fold -- no model selection on the test fold.
Each held-out fold is also evaluated as grayscale. Out-of-fold boxes are saved for crop analysis."""
import os, glob, json, random, shutil, argparse, xml.etree.ElementTree as ET
import numpy as np, cv2
from ultralytics import YOLO

ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=25); ap.add_argument("--k", type=int, default=5)
ap.add_argument("--workers", type=int, default=4); ap.add_argument("--hf_n", type=int, default=2000); args = ap.parse_args()
ROOT = os.path.abspath("."); OUT = f"{ROOT}/data/det/cv"; RUNS = f"{ROOT}/runs/det_cv"; random.seed(0)
TRANS = {"a": "А", "b": "Б", "v": "В", "g": "Г", "d": "Д", "ye": "Е", "z": "З", "i": "И", "k": "К", "l": "Л", "m": "М", "n": "Н",
         "q": "Ө", "p": "П", "r": "Р", "s": "С", "t": "Т", "u": "У", "uu": "Ү", "h": "Х", "ts": "Ц", "ch": "Ч", "e": "Э", "ya": "Я"}

xmls = sorted(glob.glob(f"{ROOT}/data/raw/github_alpr/*.xml"))
def plates_of(x):
    r = ET.parse(x).getroot(); objs = [(o.findtext("name", ""), [int(o.findtext(f"bndbox/{k}", "0")) for k in ("xmin", "ymin", "xmax", "ymax")]) for o in r.findall("object")]
    out = []
    for nm, pb in objs:
        if nm != "plate": continue
        ch = [(n, b) for n, b in objs if n != "plate" and b[0] >= pb[0] - 5 and b[2] <= pb[2] + 5 and b[1] >= pb[1] - 5 and b[3] <= pb[3] + 5]
        d = "".join(n for n, _ in sorted([c for c in ch if c[0].isdigit()], key=lambda t: t[1][0]))
        l = "".join(TRANS.get(n, "?") for n, _ in sorted([c for c in ch if not c[0].isdigit()], key=lambda t: t[1][0]))
        out.append({"text": d + l, "box": pb, "chars": [b for _, b in ch]})
    return out
P = {x: plates_of(x) for x in xmls}
parent = {}
def find(a):
    while parent.setdefault(a, a) != a: a = parent[a]
    return a
for x in xmls:
    for p in P[x]: parent[find(p["text"])] = find(x)
groups = {}
for x in xmls: groups.setdefault(find(x), []).append(x)
glist = sorted(groups.values(), key=len, reverse=True); folds = [[] for _ in range(args.k)]
for g in glist: min(folds, key=len).extend(g)            # balanced greedy assignment
print("fold sizes (images):", [len(f) for f in folds])

def yolo_label(x):
    r = ET.parse(x).getroot(); W = int(r.findtext("size/width", "0")); H = int(r.findtext("size/height", "0"))
    return "".join(f"0 {(b[0]+b[2])/2/W:.6f} {(b[1]+b[3])/2/H:.6f} {(b[2]-b[0])/W:.6f} {(b[3]-b[1])/H:.6f}\n" for b in (p["box"] for p in P[x]))
hf = sorted(glob.glob(f"{ROOT}/data/det/hf_plates/images/train/*")); random.shuffle(hf); hf = hf[:args.hf_n]
results = []; oof = {}
for k in range(args.k):
    d = f"{OUT}/fold{k}"; shutil.rmtree(d, ignore_errors=True)
    for s in ("train", "val", "valgray"):
        os.makedirs(f"{d}/images/{s}", exist_ok=True); os.makedirs(f"{d}/labels/{s}", exist_ok=True)
    for f in hf:
        st = os.path.splitext(os.path.basename(f))[0]; os.link(f, f"{d}/images/train/{os.path.basename(f)}")
        shutil.copy(f"{ROOT}/data/det/hf_plates/labels/train/{st}.txt", f"{d}/labels/train/{st}.txt")
    for j, fx in enumerate(folds):
        for x in fx:
            st = os.path.basename(x)[:-4]; img = x[:-4] + ".jpg"; lab = yolo_label(x)
            if j == k:
                os.link(img, f"{d}/images/val/{st}.jpg"); open(f"{d}/labels/val/{st}.txt", "w").write(lab)
                g = cv2.cvtColor(cv2.cvtColor(cv2.imread(img), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
                cv2.imwrite(f"{d}/images/valgray/{st}.jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 95]); open(f"{d}/labels/valgray/{st}.txt", "w").write(lab)
            else:
                for r in range(15):
                    os.link(img, f"{d}/images/train/{st}_r{r}.jpg"); open(f"{d}/labels/train/{st}_r{r}.txt", "w").write(lab)
    open(f"{d}/data.yaml", "w").write(f"path: {d}\ntrain: images/train\nval: images/val\nnames:\n  0: plate\n")
    open(f"{d}/gray.yaml", "w").write(f"path: {d}\ntrain: images/train\nval: images/valgray\nnames:\n  0: plate\n")
    m = YOLO(f"{ROOT}/runs/det/stageA_generic/weights/best.pt")
    m.train(data=f"{d}/data.yaml", epochs=args.epochs, imgsz=640, batch=32, device=0, workers=args.workers, project=RUNS, name=f"fold{k}", exist_ok=True,
            cos_lr=True, close_mosaic=10, degrees=5, shear=3, perspective=0.0005, fliplr=0.0, mixup=0.1, lr0=0.005, plots=False, verbose=False)
    last = YOLO(f"{RUNS}/fold{k}/weights/last.pt"); row = {"fold": k, "n_images": len(folds[k]), "n_plates": sum(len(P[x]) for x in folds[k])}
    for tag, yml in (("color", "data.yaml"), ("gray", "gray.yaml")):
        r = last.val(data=f"{d}/{yml}", imgsz=640, batch=8, device=0, plots=False, verbose=False, project=f"{RUNS}/val", name=f"f{k}_{tag}", exist_ok=True)
        row[tag] = {"P": float(r.box.mp), "R": float(r.box.mr), "mAP50": float(r.box.map50), "mAP50-95": float(r.box.map)}
    for x in folds[k]:
        img = x[:-4] + ".jpg"; pr = last.predict(img, imgsz=640, conf=0.25, device=0, verbose=False)[0]
        oof[os.path.basename(x)[:-4]] = {"fold": k, "gt": P[x], "pred": [[float(v) for v in b] + [float(c)] for b, c in zip(pr.boxes.xyxy.cpu().numpy(), pr.boxes.conf.cpu().numpy())]}
    results.append(row); print("FOLD", row, flush=True)
    json.dump({"folds": results, "fold_members": [[os.path.basename(x)[:-4] for x in f] for f in folds]}, open(f"{RUNS}/cv_results.json", "w"), indent=1)
    json.dump(oof, open(f"{RUNS}/oof_predictions.json", "w"), ensure_ascii=False)
for tag in ("color", "gray"):
    for m_ in ("P", "R", "mAP50", "mAP50-95"):
        v = [r[tag][m_] for r in results]; print(f"{tag} {m_}: {np.mean(v):.4f} +- {np.std(v):.4f}")
print("CV DONE")
