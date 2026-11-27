"""Plate-level index for recogniser v2 (crops are produced on the fly by the data loader, so
training crops go through the same enlarged-crop / tilt / line-split path as inference).

Splits (all by plate string, so no plate appears in two splits):
  MLUB   : train = v1 train plates (5,901 crops);  v1 test plates -> val (1/3) + test (2/3)
           (v1 selected its best epoch on the v1 test set; v2 selects on val and reports on test)
  GitHub : train = v1 train plates (48 images), test = v1 val plates (18 images, 19 plates)
Outputs data/rec/v2/{mlub,github}_{train,val,test}.json and context crops of GitHub scenes."""
import os, sys, json, random
import cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUT = "data/rec/v2"; os.makedirs(f"{OUT}/github_ctx", exist_ok=True); random.seed(0)
ml = json.load(open("data/rec/real_mlub/meta.json", encoding="utf-8"))
old_test_plates = sorted({m["text"] for m in ml if m["split"] == "val"}); random.shuffle(old_test_plates)
val_plates = set(old_test_plates[: len(old_test_plates) // 3])
sets = {"train": [], "val": [], "test": []}
for m in ml:
    s = "train" if m["split"] == "train" else ("val" if m["text"] in val_plates else "test")
    im = cv2.imread(m["src"]); h, w = im.shape[:2]
    sets[s].append({"path": os.path.abspath(m["src"]), "box": [0, 0, w, h], "text": m["text"], "two_line": m["two_line"], "id": "mlub_" + m["image"], "ctx": False})
for s, v in sets.items():
    json.dump(v, open(f"{OUT}/mlub_{s}.json", "w", encoding="utf-8"), ensure_ascii=False)
print("MLUB plates:", {s: len(v) for s, v in sets.items()}, "| unique strings:", {s: len({x['text'] for x in v}) for s, v in sets.items()})
tr = {x["text"] for x in sets["train"]}; print("overlap train/val", len(tr & {x['text'] for x in sets['val']}), "train/test", len(tr & {x['text'] for x in sets['test']}))

gh = json.load(open("data/rec/real_github/meta.json", encoding="utf-8"))
gsets = {"train": [], "test": []}
for m in gh:
    s = "train" if m["split"] == "train" else "test"
    im = cv2.imread(f"data/raw/github_alpr/{m['image']}.jpg"); H, W = im.shape[:2]
    x1, y1, x2, y2 = m["box"]; bw, bh = x2 - x1, y2 - y1
    cx1, cy1 = max(0, int(x1 - 0.6 * bw)), max(0, int(y1 - 0.8 * bh)); cx2, cy2 = min(W, int(x2 + 0.6 * bw)), min(H, int(y2 + 0.8 * bh))
    p = os.path.abspath(f"{OUT}/github_ctx/{m['image']}_{m['plate']}.png"); cv2.imwrite(p, im[cy1:cy2, cx1:cx2])
    gsets[s].append({"path": p, "box": [x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1], "text": m["text"], "two_line": m["two_line"], "id": f"gh_{m['image']}_{m['plate']}", "ctx": True})
for s, v in gsets.items():
    json.dump(v, open(f"{OUT}/github_{s}.json", "w", encoding="utf-8"), ensure_ascii=False)
print("GitHub plates:", {s: len(v) for s, v in gsets.items()})
