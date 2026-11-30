"""CTC decoders.

* greedy           : arg-max per time step, collapse repeats, drop blanks (unconstrained)
* constrained beam : CTC prefix beam search whose prefixes must follow the plate grammar
                     (4 digits + ДК | 3 letters), so digit/letter confusions such as 0/О,
                     3/З, 8/В and impossible lengths can never be emitted.
* extra_digits     : the digit group may hold up to 4 + extra_digits digits during the search; the
                     surplus digits (typically the Soyombo emblem or a bolt read as a digit on the
                     left of the new blue plates: "42050" for 2050) are then removed, lowest
                     confidence first, so the remaining 4 digits are the real ones.
Confidence of a decoded string = mean over its characters of the best posterior along the
CTC Viterbi (forced) alignment of that string.
"""
import math
import numpy as np
from .charset import CHAR2IDX, IDX2CHAR, BLANK, DIGITS, LETTERS
from . import plate_rules as PR

DIGIT_IDX = np.array([CHAR2IDX[c] for c in DIGITS])
LETTER_IDX = np.array([CHAR2IDX[c] for c in LETTERS])


def greedy(prob):
    """prob: (T, C) posteriors. Returns text."""
    idx = prob.argmax(1); out, prev = [], None
    for i in idx:
        if i != prev and i != BLANK:
            out.append(IDX2CHAR[int(i)])
        prev = i
    return "".join(out)


def _lse(a, b):
    if a == -math.inf: return b
    if b == -math.inf: return a
    m = max(a, b); return m + math.log(math.exp(a - m) + math.exp(b - m))


def _n_lead_digits(s):
    return len(s) - len(s.lstrip(DIGITS))


def _allowed(pfx, kind, extra):
    """Symbol classes ('digit' / 'letter') that may follow `pfx`, allowing `extra` surplus digits."""
    nd = _n_lead_digits(pfx)
    core = pfx[:4] + pfx[nd:] if (kind != "letters" and nd > 4) else pfx
    s = {PR.allowed_next(core, kind)} - {None}
    if extra and kind != "letters" and nd == len(pfx) and 4 <= nd < 4 + extra:
        s.add("digit")
    return s


def drop_extra_digits(prob, text):
    """Removes surplus leading digits (more than 4), lowest CTC confidence first."""
    nd = _n_lead_digits(text)
    if nd <= 4: return text
    cc = char_confidences(prob, text)[:nd]
    drop = set(sorted(range(nd), key=lambda i: cc[i])[:nd - 4])
    return "".join(ch for i, ch in enumerate(text[:nd]) if i not in drop) + text[nd:]


def constrained_beam(prob, kind="full", beam=8, topk=6, extra_digits=0):
    """CTC prefix beam search restricted to the plate grammar. Returns (text, complete, logp)."""
    T = prob.shape[0]
    logp = np.log(np.clip(prob, 1e-12, 1.0))
    beams = {"": (0.0, -math.inf)}  # prefix -> (log p_blank, log p_nonblank)
    for t in range(T):
        lp = logp[t]
        cand = set(np.argsort(-lp)[:topk].tolist())
        nb = {}
        def add(pfx, pb, pnb):
            ob, onb = nb.get(pfx, (-math.inf, -math.inf)); nb[pfx] = (_lse(ob, pb), _lse(onb, pnb))
        for pfx, (pb, pnb) in beams.items():
            tot = _lse(pb, pnb)
            add(pfx, tot + lp[BLANK], -math.inf)                      # blank
            if pfx:                                                    # repeat last char
                add(pfx, -math.inf, pnb + lp[CHAR2IDX[pfx[-1]]])
            kinds = _allowed(pfx, kind, extra_digits)
            if not kinds:
                continue
            # always consider the best allowed symbol of each class, plus any allowed top-k symbol
            best_allowed = {int(pool[np.argmax(lp[pool])]) for k_, pool in (("digit", DIGIT_IDX), ("letter", LETTER_IDX)) if k_ in kinds}
            for c in cand | best_allowed:
                if c == BLANK or c not in IDX2CHAR: continue
                ch = IDX2CHAR[c]
                if ("digit" if ch.isdigit() else "letter") not in kinds: continue
                new = pfx + ch
                if pfx and ch == pfx[-1]:
                    add(new, -math.inf, pb + lp[c])                   # needs a blank in between
                else:
                    add(new, -math.inf, tot + lp[c])
        beams = dict(sorted(nb.items(), key=lambda kv: -_lse(*kv[1]))[:beam])
    scored = sorted(((_lse(*v), k) for k, v in beams.items()), reverse=True)
    for s, k in scored:
        k = drop_extra_digits(prob, k) if extra_digits and kind != "letters" else k
        if PR.is_complete(k, kind):
            return k, True, s
    k = scored[0][1]
    return (drop_extra_digits(prob, k) if extra_digits and kind != "letters" else k), False, scored[0][0]


def char_confidences(prob, text):
    """Per-character confidence from the CTC Viterbi alignment of `text`."""
    if not text:
        return []
    lab = [CHAR2IDX[c] for c in text]
    ext = [BLANK]
    for l in lab: ext += [l, BLANK]
    S, T = len(ext), prob.shape[0]
    lp = np.log(np.clip(prob[:, ext], 1e-12, 1.0))
    D = np.full((T, S), -np.inf); B = np.zeros((T, S), np.int64)
    D[0, 0] = lp[0, 0]
    if S > 1: D[0, 1] = lp[0, 1]
    for t in range(1, T):
        for s in range(S):
            cands = [(D[t - 1, s], s)]
            if s >= 1: cands.append((D[t - 1, s - 1], s - 1))
            if s >= 2 and ext[s] != BLANK and ext[s] != ext[s - 2]: cands.append((D[t - 1, s - 2], s - 2))
            v, b = max(cands); D[t, s] = v + lp[t, s]; B[t, s] = b
    s = S - 1 if D[T - 1, S - 1] >= (D[T - 1, S - 2] if S > 1 else -np.inf) else S - 2
    conf = [0.0] * len(lab)
    for t in range(T - 1, -1, -1):
        if ext[s] != BLANK:
            k = (s - 1) // 2; conf[k] = max(conf[k], float(prob[t, ext[s]]))
        s = B[t, s] if t > 0 else s
    return conf
