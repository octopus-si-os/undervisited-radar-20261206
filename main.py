import json
import math
import os
import statistics

W = [1.0 / math.log2(i + 2) for i in range(10)]
CW = [sum(W[:k]) for k in range(11)]

W_OLD = (0.0685, 9.0763, 8.0288, 3.0300, 2.5443, 9.9667, 0.1017, 0.2248)
W_YNG = (-0.0880, 9.4287, 0.1666, 0.3087, 13.9545, -0.2000, 0.5557, 0.5794)
SIG_YNG = 0.7546
SIG_OLD = 0.4409
W_CAL = (-0.8044, 1.4151, 4.9188)
TAIL_SLOPE = 94.44
TAU = 10.0

LOG_FAV_CAP = math.log(0.09)
LOG_FAV_REF = math.log(0.05)
LOG_SES_CAP = math.log(18.0)
LOG_SES_REF = math.log(12.0)


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def linreg(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0, (ys[0] if ys else 0.0), 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sl = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx > 0.0 else 0.0
    return sl, my - sl * mx, sxx


def sigmoid(x):
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def convolve(dp, p):
    q = 1.0 - p
    ndp = [0.0] * 11
    for c, v in enumerate(dp):
        ndp[c] += v * q
        ndp[10 if c == 10 else c + 1] += v * p
    return ndp


def choose_list(cands, tail_lambda):
    pool = cands[:30]
    ps = [c[0] for c in pool]
    m = len(ps)
    if m == 0:
        return []

    tail = [0.0] * 11
    if tail_lambda > 1e-9:
        cur = math.exp(-tail_lambda)
        for c in range(10):
            tail[c] = cur
            cur *= tail_lambda / (c + 1)
        tail[10] = max(0.0, 1.0 - sum(tail[:10]))
    else:
        tail[0] = 1.0

    dp_all = tail[:]
    for p in ps:
        dp_all = convolve(dp_all, p)

    best_k = 0
    best_val = dp_all[0]
    top_k = min(10, m)

    dp_loo = []
    for i in range(top_k):
        dp = tail[:]
        for j, pj in enumerate(ps):
            if j != i:
                dp = convolve(dp, pj)
        dp_loo.append(dp)

    for k in range(1, top_k + 1):
        es = 0.0
        for i in range(k):
            pi = ps[i]
            if pi < 1e-9:
                continue
            dp = dp_loo[i]
            es += W[i] * pi * sum(dp[c] / CW[max(k, min(10, c + 1))] for c in range(11))
        if es > best_val:
            best_val = es
            best_k = k

    return [pool[i][1] for i in range(best_k)]


def rank_snapshot(data):
    games = data.get("games") if isinstance(data, dict) else None
    if not isinstance(games, list) or not games:
        return []

    est_slopes = []
    for g in games:
        if not isinstance(g, dict):
            continue
        visits = g.get("visits")
        if not is_num(visits) or visits < 25000:
            continue
        dv = g.get("daily_visits")
        if not isinstance(dv, list):
            continue
        nz = [(t, float(v)) for t, v in enumerate(dv) if is_num(v) and v > 0]
        if len(nz) >= 7:
            max_jump = max((nz[k][1] / max(1.0, nz[k - 1][1]) for k in range(1, len(nz))), default=1.0)
            if max_jump < 3.5:
                sl, _, _ = linreg([p[0] for p in nz], [math.log(p[1]) for p in nz])
                est_slopes.append(sl)
    mkt = statistics.median(est_slopes) if len(est_slopes) >= 5 else 0.0

    feats = []
    seen = set()
    n_g06 = 0
    n_elig_old = 0

    for g in games:
        if not isinstance(g, dict):
            continue
        gid = g.get("id")
        visits = g.get("visits")
        if not isinstance(gid, str) or gid in seen:
            continue
        if not is_num(visits) or visits >= 25000:
            continue
        seen.add(gid)

        dv = g.get("daily_visits")
        if not isinstance(dv, list) or not dv:
            continue
        clean_dv = [float(v) if is_num(v) and v > 0 else 0.0 for v in dv]
        first_pos = next((t for t, v in enumerate(clean_dv) if v > 0.0), len(clean_dv))
        active = clean_dv[first_pos:]
        length = len(active)
        if length == 0:
            continue

        v0 = max(1.0, float(visits))
        fav_raw = g.get("favorites")
        fav = max(0.0, float(fav_raw)) if is_num(fav_raw) else 0.0
        fav_rate = max(1e-4, fav / v0)
        sess_raw = g.get("avg_session_min")
        sess = max(0.5, float(sess_raw)) if is_num(sess_raw) and sess_raw > 0 else 10.0

        jumps = [(active[k] / max(1.0, active[k - 1]), k) for k in range(1, length)]
        max_jump, jump_pos = max(jumps, default=(1.0, 0))
        is_spike = 1.0 if (length >= 3 and max_jump >= 2.8) else 0.0

        if is_spike > 0.5 and jump_pos >= 1:
            pre = active[:jump_pos]
            lvl = max(1.0, float(statistics.median(pre)))
            if len(pre) >= 2:
                sl_raw, _, sxx = linreg(list(range(len(pre))), [math.log(max(0.5, v)) for v in pre])
                sl = clamp(sl_raw, -0.2, 0.2)
            else:
                sl, sxx = 0.0, 0.0
        else:
            xs = list(range(length))
            ys = [math.log(max(0.5, v)) for v in active]
            sl, ic, sxx = linreg(xs, ys)
            if length == 1:
                lvl = active[-1]
            elif length <= 4:
                sl_tmp = (sxx / (sxx + TAU)) * (sl - mkt) + mkt
                lvl = math.exp(clamp(sum(ys) / length + sl_tmp * (length - 1) * 0.5, -20.0, 20.0))
            else:
                lvl = math.exp(clamp(ic + sl * (length - 1), -20.0, 20.0))

        lvl = clamp(lvl, 1.0, 1e7)
        sl_ex = (sxx / (sxx + TAU)) * (sl - mkt)
        f_cap = min(math.log(fav_rate), LOG_FAV_CAP) - LOG_FAV_REF
        s_cap = min(math.log(sess), LOG_SES_CAP) - LOG_SES_REF

        if length >= 6 and is_spike < 0.5:
            n_elig_old += 1
            if sl > 0.06:
                n_g06 += 1

        if length >= 6:
            sl_g = max(0.0, sl_ex - 0.02)
            sl_neg = min(0.0, sl_ex)
            spk_tail = is_spike * math.log(max(1.0, active[-1] / lvl))
            pred = dot(W_OLD, (1.0, sl_g, sl_neg, sl_g * f_cap, sl_g * s_cap, mkt, s_cap, spk_tail))
            sig = SIG_OLD
        else:
            is_age1 = 1.0 if length == 1 else 0.0
            log_day1 = math.log(max(1.0, active[0]))
            pred = dot(W_YNG, (1.0, sl_ex, f_cap, s_cap, mkt, log_day1 - 6.5, is_age1, is_age1 * f_cap))
            sig = SIG_YNG

        margin = math.log(30.0 * lvl) + pred - math.log(max(1.0, 100000.0 - v0))
        z = clamp(margin / sig, -30.0, 30.0)
        feats.append((z, gid))

    gf06 = n_g06 / n_elig_old if n_elig_old >= 10 else 0.15
    cands = [(sigmoid(W_CAL[0] + W_CAL[1] * z + W_CAL[2] * gf06), gid) for z, gid in feats]
    cands.sort(key=lambda item: (-item[0], item[1]))
    return choose_list(cands, TAIL_SLOPE * max(0.0, mkt))


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(in_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        picks = rank_snapshot(data)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(picks, separators=(",", ":")))
        os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()
