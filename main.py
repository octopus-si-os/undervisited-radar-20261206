import json
import os
from math import log


inp = os.getenv("MAKEFUN_INPUT_DIR", "/input")
out = os.getenv("MAKEFUN_OUTPUT_DIR", "/output")

for fn in os.listdir(inp):
    if not fn.endswith(".in"):
        continue
    rows, slopes = [], []
    for g in json.load(open(f"{inp}/{fn}"))["games"]:
        lx = [log(x) for x in g["daily_visits"] if x > 0]
        k = len(lx)
        if not k:
            continue
        m = sum(lx) / k
        t = (k - 1) / 2
        st = k * (k * k - 1) / 12
        s = sum((i - t) * x for i, x in enumerate(lx)) / st if st else 0
        v = g["visits"]
        if v >= 25000:
            if st:
                slopes.append(s)
        elif lx[0] < (6.9 if k > 13 else 7.36):
            if max(x - m - s * (i - t) for i, x in enumerate(lx)) < 1:
                f = g["favorites"]
                a = g["avg_session_min"]
                q = f / (f + 0.04 * v) + a / (a + 8)
                rows.append((g["id"], m - log(100000 - v), t, s, st, q))
    slopes.sort()
    p = slopes[len(slopes) // 2] if slopes else 0
    scored = []
    if p >= -0.017:
        for gid, base, t, s, st, q in rows:
            e = (s - p) * st / (st + 30)
            sv = base + (p + e) * t + q * (0.7 + 12 * max(0, e - 0.04))
            scored.append((sv, gid))
        scored.sort(reverse=True)
    picks = [gid for sv, gid in scored[:10] if sv >= -3.32 - 10 * p]
    if not picks and scored:
        picks = [scored[0][1]]
    with open(f"{out}/{fn[:-3]}.out", "w") as fh:
        json.dump(picks, fh)
