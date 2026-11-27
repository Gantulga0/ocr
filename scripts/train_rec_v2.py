"""Recogniser v2 training: grayscale input, enlarged/tilted on-the-fly crops, grammar-constrained
evaluation, model selection on a held-out validation split (test is only reported).

Per epoch it logs: train CTC loss, val CTC loss, val/test full-plate accuracy (constrained and greedy
decoding) and CER, for MLUB (val, test) and GitHub (test)."""
import os, sys, json, random, argparse, time, math
import numpy as np, cv2, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mn_alpr.charset import encode
from mn_alpr.crnn import CRNN, preprocess, save_crnn, IMG_H, IMG_W
from mn_alpr.pipeline import find_split_row, PAD_X, PAD_Y
from mn_alpr.geometry import warp_tilt, warp_scene_tilt
from mn_alpr import decode as D, plate_rules as PR
from mn_alpr.metrics import levenshtein

V2 = "data/rec/v2"
# v3 switches (set from the command line in main)
ROLL_AUG = PRIOR_SPLIT = INVERT_AUG = False


def photometric(a, strong=True):
    a = a.astype(np.float32) * random.uniform(0.6, 1.3) + random.uniform(-30, 30)
    a = np.clip(a + np.random.normal(0, random.uniform(0, 8), a.shape), 0, 255).astype(np.uint8)
    if random.random() < 0.3: a = cv2.GaussianBlur(a, (3, 3), 0)
    if strong and random.random() < 0.2:
        k = random.choice([3, 5]); ker = np.zeros((k, k)); ker[k // 2, :] = 1 / k; a = cv2.filter2D(a, -1, ker)
    if strong and random.random() < 0.3:
        _, e = cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, random.randint(35, 90)]); a = cv2.imdecode(e, 1)
    return a


def plate_crop(p, train, tilt, pad=None, pitch=0.0, yaw=0.0, return_y=False, roll=0.0):
    """Crop of a plate record as the pipeline would see it. Returns BGR crop (and the plate's
    top/bottom row inside the crop, used as the prior for the two-line split)."""
    im = cv2.imread(p["path"]); box = list(p["box"])
    if not p["ctx"] and p["two_line"]:                    # undo MLUB stretching of square plates
        im = cv2.resize(im, (int(im.shape[0] * 1.25), im.shape[0])); box = [0, 0, im.shape[1], im.shape[0]]
    if train and tilt and random.random() < 0.5:
        pitch, yaw = random.uniform(0, 50), random.uniform(-25, 25)
    if train and ROLL_AUG and random.random() < 0.5:
        roll = random.uniform(-6, 6)                      # residual roll after deskewing
    if roll:
        x1, y1, x2, y2 = box; cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        M = cv2.getRotationMatrix2D((cx, cy), roll, 1.0); im = cv2.warpAffine(im, M, (im.shape[1], im.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        c = cv2.transform(np.float32([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]]), M)[0]
        box = [float(c[:, 0].min()), float(c[:, 1].min()), float(c[:, 0].max()), float(c[:, 1].max())]
    if pitch or yaw:
        if p["ctx"]:
            im, box = warp_scene_tilt(im, box, pitch, yaw, random.uniform(1.0, 3.0) if train else 1.5)
        else:
            im = warp_tilt(im, pitch, yaw, random.uniform(1.0, 3.0) if train else 1.5); box = [0, 0, im.shape[1], im.shape[0]]
    x1, y1, x2, y2 = box; bw, bh = x2 - x1, y2 - y1
    if train:
        px, py = random.uniform(0.0, 0.18), random.uniform(0.0, 0.35)
        jx, jy = bw * 0.04, bh * 0.04
        x1 += random.uniform(-jx, jx); x2 += random.uniform(-jx, jx); y1 += random.uniform(-jy, jy); y2 += random.uniform(-jy, jy)
    else:
        px, py = pad if pad else (PAD_X, PAD_Y)
    X1, Y1, X2, Y2 = int(x1 - px * bw), int(y1 - py * bh), int(x2 + px * bw), int(y2 + py * bh)
    H, W = im.shape[:2]
    t, b, l, r = max(0, -Y1), max(0, Y2 - H), max(0, -X1), max(0, X2 - W)
    if t or b or l or r:
        im = cv2.copyMakeBorder(im, t, b, l, r, cv2.BORDER_REPLICATE); X1 += l; X2 += l; Y1 += t; Y2 += t
    c = im[Y1:Y2, X1:X2]
    return (c, (y1 + t - Y1, y2 + t - Y1)) if return_y else c


def split_lines(crop, two_line, plate_y=None):
    if not two_line:
        return [(crop, "full")]
    h = crop.shape[0]; rr = find_split_row(crop, plate_y if PRIOR_SPLIT else None); ov = int(0.05 * h)
    return [(crop[:min(h, rr + ov)], "digits"), (crop[max(0, rr - ov):], "letters")]


class RealDS(Dataset):
    """One item per text line of a real plate record."""
    def __init__(self, plates, train, gray, tilt):
        self.items = [(p, part) for p in plates for part in ((0, 1) if p["two_line"] else (0,))]
        self.train, self.gray, self.tilt = train, gray, tilt

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        p, part = self.items[i]
        crop, py = plate_crop(p, self.train, self.tilt, return_y=True)
        img, kind = split_lines(crop, p["two_line"], py)[part]
        text = p["text"] if kind == "full" else (p["text"][:4] if kind == "digits" else p["text"][4:])
        if self.train:
            img = photometric(img)
            if INVERT_AUG and random.random() < 0.1:
                img = 255 - img                           # light-on-dark plates of every series
        return preprocess(img, gray=self.gray), text


class SynthDS(Dataset):
    def __init__(self, root, gray):
        self.items = [(os.path.join(root, a), b) for a, b in (l.rstrip("\n").split("\t") for l in open(f"{root}/labels.txt", encoding="utf-8") if l.strip())]
        self.gray = gray

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        p, t = self.items[i]; a = cv2.imread(p)
        if a is None: a = np.full((IMG_H, IMG_W, 3), 127, np.uint8)
        return preprocess(photometric(a, strong=False), gray=self.gray), t


def collate(b):
    x = torch.stack([i[0] for i in b]); texts = [i[1] for i in b]
    tg = [torch.tensor(encode(t), dtype=torch.long) for t in texts]
    return x, torch.cat(tg), torch.tensor([len(t) for t in tg]), texts


@torch.no_grad()
def eval_plates(model, plates, device, gray, pad=None, pitch=0.0, yaw=0.0, ctc=None):
    """Plate-level accuracy with constrained and greedy decoding (+ CTC loss on the lines)."""
    model.eval(); rows = []; losses = []
    for i in range(0, len(plates), 64):
        chunk = plates[i:i + 64]; imgs, meta = [], []
        for j, p in enumerate(chunk):
            crop, py = plate_crop(p, False, False, pad, pitch, yaw, return_y=True)
            for img, kind in split_lines(crop, p["two_line"], py):
                imgs.append(preprocess(img, gray=gray)); meta.append((j, kind))
        x = torch.stack(imgs).to(device)
        logits = model(x).float()
        if ctc is not None:
            tx = [chunk[j]["text"] if k == "full" else (chunk[j]["text"][:4] if k == "digits" else chunk[j]["text"][4:]) for j, k in meta]
            tg = [torch.tensor(encode(t)) for t in tx]
            lp = logits.log_softmax(-1).permute(1, 0, 2)
            losses.append(float(ctc(lp, torch.cat(tg).to(device), torch.full((len(tg),), lp.size(0), dtype=torch.long), torch.tensor([len(t) for t in tg]))))
        prob = logits.softmax(-1).cpu().numpy()
        res = {j: ["", ""] for j in range(len(chunk))}
        for (j, kind), pr in zip(meta, prob):
            c = D.constrained_beam(pr, kind)[0]; g = PR.normalize(D.greedy(pr))
            res[j][0] += c; res[j][1] += g
        for j, p in enumerate(chunk):
            rows.append({"id": p["id"], "gt": p["text"], "pred": res[j][0], "greedy": res[j][1], "two_line": p["two_line"]})
    n = len(rows)
    out = {"n": n, "acc": sum(r["pred"] == r["gt"] for r in rows) / n, "acc_greedy": sum(r["greedy"] == r["gt"] for r in rows) / n,
           "cer": sum(levenshtein(r["pred"], r["gt"]) for r in rows) / sum(len(r["gt"]) for r in rows),
           "cer_greedy": sum(levenshtein(r["greedy"], r["gt"]) for r in rows) / sum(len(r["gt"]) for r in rows)}
    if losses: out["loss"] = float(np.mean(losses))
    model.train(); return out, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", default="data/rec/synth_v2"); ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bs", type=int, default=256); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--gray", type=int, default=1); ap.add_argument("--tilt", type=int, default=1)
    ap.add_argument("--mlub_rep", type=int, default=3); ap.add_argument("--gh_rep", type=int, default=40)
    ap.add_argument("--v3", type=int, default=0, help="1 = roll aug, box-prior line split, inversion aug")
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--out", default="runs/rec_v2/full"); ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
    global ROLL_AUG, PRIOR_SPLIT, INVERT_AUG
    ROLL_AUG = PRIOR_SPLIT = INVERT_AUG = bool(args.v3)
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed); device = "cuda"
    L = lambda n: json.load(open(f"{V2}/{n}.json", encoding="utf-8"))
    ml_tr, ml_va, ml_te, gh_tr, gh_te = L("mlub_train"), L("mlub_val"), L("mlub_test"), L("github_train"), L("github_test")
    real = RealDS(ml_tr * args.mlub_rep + gh_tr * args.gh_rep, True, bool(args.gray), bool(args.tilt))
    syn = SynthDS(args.synth, bool(args.gray))
    ds = torch.utils.data.ConcatDataset([syn, real])
    print(f"train lines: synth {len(syn)} + real {len(real)} (MLUB {len(ml_tr)} plates x{args.mlub_rep}, GitHub {len(gh_tr)} x{args.gh_rep}) | gray={args.gray} tilt={args.tilt}", flush=True)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=args.workers, collate_fn=collate, drop_last=True, persistent_workers=True)
    model = CRNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(dl), pct_start=0.1)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True); best = -1; hist = []
    cfg = {"gray": bool(args.gray), "version": 3 if args.v3 else 2, "tilt_aug": bool(args.tilt), "pad_x": PAD_X, "pad_y": PAD_Y, "v3": bool(args.v3)}
    for ep in range(args.epochs):
        t0 = time.time(); tot = n = 0
        for x, tg, tl, _ in dl:
            x = x.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            lp = logits.float().log_softmax(-1).permute(1, 0, 2)
            loss = ctc(lp, tg, torch.full((x.size(0),), lp.size(0), dtype=torch.long), tl)
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); sched.step()
            tot += loss.item(); n += 1
        va, _ = eval_plates(model, ml_va, device, bool(args.gray), ctc=ctc)
        te, _ = eval_plates(model, ml_te, device, bool(args.gray), ctc=ctc)
        gt, _ = eval_plates(model, gh_te, device, bool(args.gray), ctc=ctc)
        h = {"epoch": ep + 1, "train_loss": tot / n, "val": va, "test": te, "gh_test": gt, "lr": sched.get_last_lr()[0], "time": time.time() - t0}
        hist.append(h)
        print(f"ep {ep+1}/{args.epochs} train {tot/n:.4f} | val loss {va['loss']:.4f} acc {va['acc']:.4f} (greedy {va['acc_greedy']:.4f}) cer {va['cer']:.4f} | "
              f"test acc {te['acc']:.4f} | gh {gt['acc']:.3f} | {time.time()-t0:.0f}s", flush=True)
        score = va["acc"] - va["cer"]
        if score >= best:
            best = score; save_crnn(model, f"{args.out}/best.pt", **cfg, best_epoch=ep + 1)
        save_crnn(model, f"{args.out}/last.pt", **cfg, epoch=ep + 1)
        json.dump(hist, open(f"{args.out}/history.json", "w"), indent=1)
    print("DONE best score", best, flush=True)


if __name__ == "__main__":
    main()
