"""Pure-Python string metrics (replaces the `editdistance` C extension, which has no
Windows/macOS wheels for Python >= 3.13 and broke `pip install -r requirements.txt`)."""


def levenshtein(a: str, b: str) -> int:
    """Edit distance (insert / delete / substitute, unit cost)."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(preds, gts) -> float:
    """Character error rate over parallel lists of strings."""
    n = sum(levenshtein(p, g) for p, g in zip(preds, gts))
    d = sum(len(g) for g in gts)
    return n / max(1, d)
