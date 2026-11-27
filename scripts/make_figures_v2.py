"""Figures for the v2 report chapter -> report/latex/figures/v2_*.png"""
import os, sys, json, difflib, collections
import numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mn_alpr.charset import CHARS
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 170, "savefig.dpi": 170, "savefig.bbox": "tight"})
OUT = "report/latex/figures"; E = "runs/eval_v2"; C = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
J = lambda f: json.load(open(f, encoding="utf-8"))
NAMES = {"v1": "v1 (өнгөт, greedy, нарийн зах)", "v2_color": "v2 өнгөт", "v2_notilt": "v2 өнцгийн aug-гүй", "v2_greedy": "v2 greedy декод", "v2": "v2",
         "v3_nodeskew": "v3 налуу засалтгүй", "v3": "v3 (эцсийн)"}
def save(n): plt.savefig(f"{OUT}/{n}.png"); plt.close(); print("fig", n)

# 1. training curves train / val / test for the three v2 runs
H = {r: J(f"runs/rec_v2/{r}/history.json") for r in ("full", "color", "notilt")}; H["v3"] = J("runs/rec_v3/full/history.json")
lab = {"full": "v2 (grayscale + өнцөг)", "color": "v2 өнгөт", "notilt": "v2 өнцгийн aug-гүй", "v3": "v3"}
fig, ax = plt.subplots(1, 3, figsize=(11, 3))
for (r, h), c in zip(H.items(), C):
    e = [x["epoch"] for x in h]
    ax[0].plot(e, [x["train_loss"] for x in h], color=c, label=f"{lab[r]} сургалт"); ax[0].plot(e, [x["val"]["loss"] for x in h], color=c, ls="--", label=f"{lab[r]} val")
    ax[1].plot(e, [100 * x["val"]["acc"] for x in h], color=c, label=f"{lab[r]} val"); ax[1].plot(e, [100 * x["test"]["acc"] for x in h], color=c, ls=":", label=f"{lab[r]} test")
    ax[2].plot(e, [x["val"]["cer"] for x in h], color=c, label=f"{lab[r]} val"); ax[2].plot(e, [x["test"]["cer"] for x in h], color=c, ls=":", label=f"{lab[r]} test")
ax[0].set_yscale("log"); ax[0].set_title("CTC loss: сургалт (бүтэн), val (тасархай)"); ax[1].set_title("Бүтэн дугаар зөв, % (MLUB val / test)"); ax[1].set_ylim(80, 100)
ax[2].set_yscale("log"); ax[2].set_title("CER (MLUB val / test)")
for a in ax: a.set_xlabel("эпох"); a.legend(fontsize=6)
best = max(H["v3"], key=lambda x: x["val"]["acc"] - x["val"]["cer"])["epoch"]
for a in ax: a.axvline(best, color="gray", ls=":", lw=1)
plt.tight_layout(); save("v2_rec_curves")
fig, ax = plt.subplots(figsize=(5, 3))
for (r, h), c in zip(H.items(), C):
    ax.plot([x["epoch"] for x in h], [100 * x["gh_test"]["acc"] for x in h], color=c, label=lab[r])
ax.set_title("GitHub тест (19 дугаар), бүтэн зөв %"); ax.set_xlabel("эпох"); ax.legend(fontsize=7); save("v2_rec_curve_github")

# 2. model comparison
R = J(f"{E}/rec.json"); models = ["v1", "v2_color", "v2_notilt", "v2_greedy", "v2", "v3"]
fig, ax = plt.subplots(figsize=(9, 3.2)); x = np.arange(len(models)); w = 0.38
a1 = [100 * R[f"mlub_test/{m}"]["acc"] for m in models]; a2 = [100 * R[f"github_test/{m}"]["acc"] for m in models]
b1 = ax.bar(x - w / 2, a1, w, color=C[2], label="MLUB test (1,007)"); b2 = ax.bar(x + w / 2, a2, w, color=C[1], label="GitHub test (19)")
for bb, vv in ((b1, a1), (b2, a2)):
    for b, v in zip(bb, vv): ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", fontsize=7)
ax.axhline(95, color="r", ls="--", lw=1, label="зорилт 95%"); ax.set_xticks(x); ax.set_xticklabels([NAMES[m] for m in models], fontsize=7); ax.set_ylim(40, 103); ax.set_ylabel("бүтэн дугаар зөв, %"); ax.legend(fontsize=7)
ax.set_title("Уншигчийн харьцуулалт (тайралтын түвшин, хамгийн сайн эпохыг зөвхөн val-аар сонгосон)"); save("v2_ablation")

# 3. character confusion v2 MLUB test
rows = J(f"{E}/rec_rows_v3_mlub_test.json")
def align(gt, pr):
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, gt, pr, autojunk=False).get_opcodes():
        if tag == "equal": out += [(gt[k], gt[k]) for k in range(i1, i2)]
        elif tag == "replace":
            g, p = gt[i1:i2], pr[j1:j2]
            out += [(g[k] if k < len(g) else "∅", p[k] if k < len(p) else "∅") for k in range(max(len(g), len(p)))]
        elif tag == "delete": out += [(gt[k], "∅") for k in range(i1, i2)]
        else: out += [("∅", pr[k]) for k in range(j1, j2)]
    return out
pairs = [p for r in rows for p in align(r["gt"], r["pred"])]
labels = [c for c in CHARS if any(p[0] == c or p[1] == c for p in pairs)] + ["∅"]; idx = {c: i for i, c in enumerate(labels)}
M = np.zeros((len(labels), len(labels)))
for g, p in pairs: M[idx[g], idx[p]] += 1
Mn = M / np.maximum(M.sum(1, keepdims=True), 1)
fig, ax = plt.subplots(figsize=(9, 8)); im = ax.imshow(Mn, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=7); ax.set_yticklabels(labels, fontsize=7)
for i in range(len(labels)):
    for j in range(len(labels)):
        if M[i, j] > 0 and i != j: ax.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=5, color="red")
        elif i == j and M[i].sum() > 0: ax.text(j, i, f"{Mn[i,j]:.2f}", ha="center", va="center", fontsize=5, color="white" if Mn[i, j] > .5 else "black")
ax.set_xlabel("таамагласан"); ax.set_ylabel("үнэн"); ax.set_title(f"v3: тэмдэгтийн андуурлын матриц, MLUB test ({len(rows)} дугаар)"); plt.colorbar(im, fraction=0.03); save("v2_confusion_mlub")
conf = collections.Counter((g, p) for g, p in pairs if g != p)
json.dump({"top": conf.most_common(20), "n_chars": sum(1 for g, _ in pairs if g != "∅"), "n_err": sum(conf.values())}, open(f"{OUT}/v2_confusions.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# 4. tilt
TL = J(f"{E}/tilt.json"); fig, ax = plt.subplots(1, 3, figsize=(11, 3))
for m, c in zip(["v1", "v2_color", "v2_notilt", "v2", "v3"], C):
    for k, axis in enumerate(("pitch", "yaw")):
        d = TL[axis][m]; ax[k].plot([int(a) for a in d], [100 * v for v in d.values()], "o-", color=c, label=NAMES[m], ms=3)
ax[0].set_title("Дээрээс харах өнцөг (pitch), MLUB 300"); ax[1].set_title("Хажуунаас харах өнцөг (yaw), MLUB 300")
for m, c, mk in (("v1", C[0], "s"), ("v2", C[3], "o"), ("v3", C[4], "^")):
    d = TL["scene"][m]; ax[2].plot([int(a) for a in d], [100 * v["acc"] for v in d.values()], mk + "-", color=c, label=f"{NAMES[m]}: уншилт")
    ax[2].plot([int(a) for a in d], [100 * v["det_recall"] for v in d.values()], mk + "--", color=c, alpha=0.6, label=f"{m}: илрүүлэлт")
ax[2].set_title("Бүтэн дүрс, төгсгөл хүртэлх (GitHub 19)")
for a in ax: a.set_xlabel("өнцөг, градус"); a.set_ylabel("%"); a.legend(fontsize=6); a.set_ylim(0, 102)
plt.tight_layout(); save("v2_tilt")

# 5. margin
MG = J(f"{E}/margin.json"); fig, ax = plt.subplots(1, 3, figsize=(11, 3))
ks = list(MG["coverage_oof"]); lbl = [k.replace(",", "/") for k in ks]
ax[0].bar(lbl, [100 * MG["coverage_oof"][k] for k in ks], color=C[0]); ax[0].set_title(f"Бүх тэмдэгт тайралтад багтсан дугаар, %\n(CV out-of-fold, {MG['n_plates_oof']} дугаар)"); ax[0].set_ylim(0, 105)
for i, k in enumerate(ks): ax[0].text(i, 100 * MG["coverage_oof"][k] + 1, f"{100*MG['coverage_oof'][k]:.0f}", ha="center", fontsize=7)
ax[1].bar(lbl, [100 * MG["e2e_v2"][k] for k in ks], color=C[2]); ax[1].set_title("v3 төгсгөл хүртэлх зөв, % (GitHub 19)"); ax[1].set_ylim(0, 105)
for i, k in enumerate(ks): ax[1].text(i, 100 * MG["e2e_v2"][k] + 1, f"{100*MG['e2e_v2'][k]:.0f}", ha="center", fontsize=7)
off = MG["box_offsets"]
ax[2].boxplot([[100 * o[s] for o in off] for s in ("left", "right", "top", "bottom")], tick_labels=["зүүн", "баруун", "дээд", "доод"]); ax[2].axhline(0, color="r", ls="--", lw=1)
ax[2].set_title("Илрүүлэгчийн хайрцаг − үнэн хайрцаг\n(эерэг = илүү өргөн, сөрөг = тасалсан), % хэмжээ")
for a in ax[:2]: a.set_xlabel("зах: өргөн/өндрийн хувь (x/y)"); a.tick_params(axis="x", labelsize=7)
plt.tight_layout(); save("v2_margin")

# 6. ДК
DK = J(f"{E}/dk.json"); fig, ax = plt.subplots(figsize=(7, 3)); ms = ["v1", "v2_color", "v2_notilt", "v2", "v3"]; x = np.arange(len(ms))
ax.bar(x - 0.2, [100 * DK["synthetic"][m]["dk_acc"] for m in ms], 0.4, color=C[3], label="ДК (синтетик 400)")
ax.bar(x + 0.2, [100 * DK["synthetic"][m]["std_acc"] for m in ms], 0.4, color=C[0], label="энгийн (синтетик 400)")
for i, m in enumerate(ms):
    ax.text(i - 0.2, 100 * DK["synthetic"][m]["dk_acc"] + 1, f"{100*DK['synthetic'][m]['dk_acc']:.0f}", ha="center", fontsize=7)
    ax.text(i + 0.2, 100 * DK["synthetic"][m]["std_acc"] + 1, f"{100*DK['synthetic'][m]['std_acc']:.0f}", ha="center", fontsize=7)
ax.set_xticks(x); ax.set_xticklabels([NAMES[m] for m in ms], fontsize=7); ax.set_ylim(0, 105); ax.set_ylabel("бүтэн зөв, %"); ax.legend(fontsize=7); ax.set_title("Дипломат (ДК, 2 үсэгтэй) дугаар"); save("v2_dk")
if os.path.exists(f"{E}/dk_scene_examples.jpg"): cv2.imwrite(f"{OUT}/v2_dk_scene.jpg", cv2.imread(f"{E}/dk_scene_examples.jpg"))
if os.path.exists(f"{E}/tilt_scene_examples.jpg"): cv2.imwrite(f"{OUT}/v2_tilt_scene.jpg", cv2.imread(f"{E}/tilt_scene_examples.jpg"))

# 7. video
V = J(f"{E}/video.json"); fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
for m, c in (("v1", C[0]), ("v2", C[3]), ("v3_nodeskew", C[1]), ("v3", C[4])):
    ks = [1, 3, 5, 9]; ax[0].plot(ks, [100 * V[m]["voted_k"][str(k)] for k in ks], "o-", color=c, label=f"{NAMES[m]} (төгсгөл {100*V[m]['voted_end']:.0f}%)")
ax[0].set_xlabel("эхний k кадрын санал"); ax[0].set_ylabel("мөр зөв, %"); ax[0].set_title(f"Бичлэг: {V['v3']['n_tracks']} шошготой мөр"); ax[0].legend(fontsize=6); ax[0].set_ylim(0, 105)
vids = ["test_video1", "test_video2", "test_video3"]; x = np.arange(3); w = 0.2
for k, (m, c) in enumerate((("v1", C[0]), ("v2", C[3]), ("v3_nodeskew", C[1]), ("v3", C[4]))):
    ax[1].bar(x + (k - 1.5) * w, [100 * V[m]["per_video"][v]["voted_end"] for v in vids], w, color=c, label=NAMES[m])
ax[1].set_xticks(x); ax[1].set_xticklabels(["1: гар утас,\nхүчтэй эргэлт", "2: гар утас,\nбараан/цэнхэр", "3: тогтвортой,\nурдаас"], fontsize=7); ax[1].set_ylabel("мөрийн төгсгөлийн санал зөв, %"); ax[1].legend(fontsize=6); ax[1].set_title("Бичлэг тус бүрээр")
G = V["v3"]["gates"]
for rule, c, mk in (("mean_margin", C[1], "o"), ("min_margin", C[2], "s"), ("agreement", C[4], "^")):
    th = sorted(G[rule], key=float); wrong = [G[rule][t]["wrong_open"] for t in th]; op = [G[rule][t]["operator"] for t in th]
    ax[2].plot(op, wrong, mk + "-", color=c, label={"mean_margin": "дундаж margin", "min_margin": "тэмдэгтийн min margin", "agreement": "кадрын нийцэл"}[rule])
    for t, xx, yy in zip(th, op, wrong):
        if float(t) in (0.5, 0.8): ax[2].annotate(t, (xx, yy), fontsize=6, xytext=(3, 3), textcoords="offset points")
ax[2].set_xlabel("операторт шилжсэн мөр"); ax[2].set_ylabel("буруу дугаараар нээсэн мөр"); ax[2].set_title("v3 хаалганы дүрэм: босго өөрчлөхөд"); ax[2].legend(fontsize=7)
plt.tight_layout(); save("v2_video")

# 7b. roll
RL = J(f"{E}/roll.json"); fig, ax = plt.subplots(figsize=(5.5, 3))
for m, c, mk in (("v1", C[0], "s"), ("v2", C[3], "o"), ("v3", C[4], "^")):
    ax.plot([int(a) for a in RL[m]], [100 * v["acc"] for v in RL[m].values()], mk + "-", color=c, label=NAMES[m])
ax.set_xlabel("дугаарын эргэлт (roll), градус"); ax.set_ylabel("төгсгөл хүртэлх зөв, %"); ax.set_ylim(0, 105); ax.legend(fontsize=7); ax.set_title("Эргэлттэй дугаар (GitHub 19, бүтэн дүрс)")
save("v2_roll")
if os.path.exists(f"{E}/roll_scene_examples.jpg"): cv2.imwrite(f"{OUT}/v2_roll_scene.jpg", cv2.imread(f"{E}/roll_scene_examples.jpg"))

# 8. detector CV
CV = J("runs/det_cv/cv_results.json")["folds"]; fig, ax = plt.subplots(figsize=(6.5, 3)); x = np.arange(len(CV))
for k, (tag, c) in enumerate((("color", C[0]), ("gray", C[7 % 6]))):
    ax.bar(x + (k - 0.5) * 0.38, [f[tag]["mAP50"] for f in CV], 0.38, color=c, label=f"mAP50 {'өнгөт' if tag == 'color' else 'grayscale'}")
    ax.plot(x + (k - 0.5) * 0.38, [f[tag]["mAP50-95"] for f in CV], "k^" if k else "kv", ms=5, label=f"mAP50-95 {'өнгөт' if tag == 'color' else 'grayscale'}")
ax.set_xticks(x); ax.set_xticklabels([f"хэсэг {f['fold']}\n({f['n_images']} зураг)" for f in CV], fontsize=7); ax.set_ylim(0.5, 1.02); ax.legend(fontsize=6, loc="lower right")
ax.set_title("YOLO11n: 5 хэсэгт cross-validation (68 монгол зураг, сүүлийн жин)"); save("v2_det_cv")

# 9. latency
LT = J(f"{E}/latency.json"); fig, ax = plt.subplots(figsize=(6, 2.8)); labs = ["илрүүлэгч", "уншигч", "нийт дундаж", "p95"]
for k, (dev, c) in enumerate((("cuda", C[2]), ("cpu", C[1]))):
    v = [LT[dev]["det_ms"], LT[dev]["rec_ms"], LT[dev]["mean_ms"], LT[dev]["p95_ms"]]
    bb = ax.bar(np.arange(4) + (k - 0.5) * 0.38, v, 0.38, color=c, label="GPU (RTX 5080, FP16)" if dev == "cuda" else f"CPU ({LT['cpu_threads']} thread, FP32)")
    for b, vv in zip(bb, v): ax.text(b.get_x() + b.get_width() / 2, vv * 1.08, f"{vv:.1f}", ha="center", fontsize=7)
ax.axhline(100, color="r", ls="--", lw=1, label="зорилт 100 мс"); ax.set_yscale("log"); ax.set_xticks(range(4)); ax.set_xticklabels(labs); ax.set_ylabel("мс / 1080p кадр"); ax.legend(fontsize=7)
ax.set_title("v2 урсгалын хугацаа"); save("v2_latency")
print("V2 FIGURES DONE")
