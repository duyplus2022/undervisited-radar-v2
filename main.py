"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON from the input directory (the single <id>.in file),
ranks the eligible games (visits < 25,000) by their predicted probability of
reaching 100,000 total visits within 30 days, and writes {"ranked": [...]}
to <id>.out in the output directory.

Model: logistic regression over per-game trajectory features (recent level,
log-slopes, damped-exponential 30-day projections, spike and fade measures,
favorites share, session length, launch age, momentum, volume, zero share),
fitted on the 12 public practice snapshots. A week-kind gate built from the
drift of established games (>= 25,000 visits) returns an empty list for
weeks whose platform is collapsing, where nothing breaks out.

Standard library only. Fully deterministic: no randomness, no clock reads.
Usage: main.py [input_dir] [output_dir]   (defaults: /input /output)
"""

import json
import math
import os
import sys

ELIGIBLE_CAP = 25000
TARGET = 100000.0
MAX_PICKS = 10

# --- fitted model constants (fit on the 12 practice snapshots) --------------
# Feature order is the order returned by game_features().
FEATURE_MEANS = [
    4.5684, 4.7275, 0.0158, 0.0682, -2.3931, -2.2962, -3.3339, 1.4850,
    0.0525, 13.8987, 3.5728, 1.3978, 0.7553, 6.5440, 0.1477, 8.0603,
    4.7226, 0.1591, 0.0331, -0.4035, 0.7773,
]
FEATURE_STDS = [
    1.6632, 1.5710, 0.0955, 0.1676, 1.4075, 1.5622, 1.5789, 1.5545,
    0.0298, 7.7481, 1.5817, 2.5109, 1.2160, 1.5394, 0.2877, 1.3150,
    1.5525, 0.9546, 0.1743, 0.4995, 0.2990,
]
WEIGHTS = [
    -0.0873, 0.1918, 0.4358, -0.0878, 0.3146, 0.4430, 0.0859, -0.3291,
    0.3162, 0.1673, -0.4228, -0.3455, 0.0644, 0.1597, 0.0901, -0.1425,
    0.1207, 0.3100, -0.0179, 0.5324, 0.0874,
]
INTERCEPT = -4.3294

# Week-kind gate: established games' full-window log-slope median and mean
# both strongly negative -> a week where nothing breaks out.
GATE_MEDIAN = -0.017
GATE_MEAN = -0.010
# List length: round(expected breakouts) + this many spare picks.
LENGTH_PAD = 0


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def log_slope(vals):
    """Least-squares slope of log1p(vals) against the day index."""
    n = len(vals)
    if n < 2:
        return 0.0
    ys = [math.log1p(v) for v in vals]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for i, y in enumerate(ys):
        num += (i - mx) * (y - my)
        den += (i - mx) * (i - mx)
    return num / den if den else 0.0


def projection_total(visits, level, rate, tau):
    """Projected total visits 30 days out.

    The current daily level grows at log-rate `rate`, with the growth itself
    decaying with time constant `tau` days (damped exponential): the level on
    day t is level * exp(rate * tau * (1 - exp(-t / tau))).
    """
    if level <= 0.0:
        return float(visits)
    total = float(visits)
    for t in range(1, 31):
        cum = rate * tau * (1.0 - math.exp(-t / tau))
        total += level * math.exp(cum)
    return total


def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def game_features(game):
    """Feature vector for one game (see FEATURE_MEANS for the order)."""
    daily = [float(v) for v in (game.get("daily_visits") or [0])]
    visits = float(game.get("visits") or 0)
    favorites = float(game.get("favorites") or 0)
    session = float(game.get("avg_session_min") or 0.0)
    age = float(game.get("days_since_release") or 1)
    n = len(daily)

    last3 = daily[-3:]
    last7 = daily[-7:]
    lvl3 = median(last3)
    lvl1 = daily[-1]
    lvl2 = median(daily[-2:])
    level = sum(last3) / len(last3)

    # Active window: from the first nonzero day (pre-release days are 0).
    start = 0
    while start < n and daily[start] == 0:
        start += 1
    active = daily[start:] if start < n else daily[-1:]
    slope_act = _clip(log_slope(active), -0.35, 0.35)
    slope7 = _clip(log_slope(last7), -0.35, 0.35)
    slope4 = _clip(log_slope(daily[-4:]), -0.35, 0.35)

    med7 = median(last7)
    max7 = max(last7) if last7 else 0.0
    spike = max7 / (med7 + 1.0)
    # Fade: how far the last two days have fallen from the week's peak.
    mean_last2 = sum(daily[-2:]) / len(daily[-2:])
    fade = math.log((mean_last2 + 1.0) / (max7 + 1.0))
    # Sustain: share of the last 7 days at at least half the week's peak.
    sustain = (
        sum(1 for v in last7 if v >= 0.5 * max7) / len(last7) if max7 > 0 else 0.0
    )

    # Projection rate: a spiking game that is already fading is projected at
    # its recent (falling) rate, not at its flattering whole-window slope.
    rate = slope_act
    if spike > 4.0:
        rate = min(rate, slope4)
    rate = _clip(rate, -0.20, 0.25)
    proj12 = projection_total(visits, level, rate, 12.0)
    proj25 = projection_total(visits, level, rate, 25.0)

    needed_avg = max((TARGET - visits) / 30.0, 1.0)
    feat_need = math.log((level + 1.0) / (needed_avg + 1.0))

    fav_share = favorites / max(visits, 1.0)
    new_launch = 1.0 if age <= 14 else 0.0
    new_x_level = new_launch * math.log1p(lvl3)

    if n >= 14:
        prev7 = daily[-14:-7]
        mom7 = math.log((sum(last7) + 1.0) / (sum(prev7) + 1.0))
    elif n >= 2:
        half = n // 2
        mom7 = math.log((sum(daily[half:]) + 1.0) / (sum(daily[:half]) + 1.0))
    else:
        mom7 = 0.0
    mom7 = _clip(mom7, -3.0, 3.0)

    week_vol = math.log1p(sum(daily[-7:]))
    zero_share = sum(1 for v in daily if v == 0) / n
    short_mom = math.log((lvl1 + 1.0) / (lvl3 + 1.0))

    return [
        math.log1p(lvl3),
        math.log1p(lvl1),
        slope_act,
        slope7,
        math.log(proj12 / TARGET),
        math.log(proj25 / TARGET),
        feat_need,
        math.log1p(spike),
        fav_share,
        session,
        math.log(max(age, 1.0)),
        new_x_level,
        mom7,
        week_vol,
        zero_share,
        math.log1p(visits),
        math.log1p(lvl2),
        short_mom,
        slope4,
        fade,
        sustain,
    ]


def breakout_probability(game):
    feats = game_features(game)
    z = INTERCEPT
    for w, x, mu, sd in zip(WEIGHTS, feats, FEATURE_MEANS, FEATURE_STDS):
        z += w * _clip((x - mu) / sd, -6.0, 6.0)
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def established_drift(games):
    """Median and mean full-window log-slope of established games."""
    slopes = [
        log_slope([float(v) for v in (g.get("daily_visits") or [0])])
        for g in games
        if float(g.get("visits") or 0) >= ELIGIBLE_CAP
    ]
    if not slopes:
        return 0.0, 0.0
    return median(slopes), sum(slopes) / len(slopes)


def rank_games(snapshot):
    games = snapshot.get("games") or []
    med, mean = established_drift(games)
    if med < GATE_MEDIAN and mean < GATE_MEAN:
        return []
    scored = []
    total_p = 0.0
    for g in games:
        if float(g.get("visits") or 0) >= ELIGIBLE_CAP:
            continue
        p = breakout_probability(g)
        scored.append((g.get("id"), p))
        total_p += p
    scored.sort(key=lambda item: (-item[1], item[0]))
    k = int(round(total_p)) + LENGTH_PAD
    k = max(0, min(MAX_PICKS, k))
    if k == 0 and scored:
        # Not a gated week, so something may break out: always name the
        # single likeliest game rather than nobody.
        k = 1
    return [gid for gid, _ in scored[:k]]


def main(argv):
    input_dir = argv[1] if len(argv) > 1 else "/input"
    output_dir = argv[2] if len(argv) > 2 else "/output"
    os.makedirs(output_dir, exist_ok=True)
    for name in sorted(os.listdir(input_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(input_dir, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_games(snapshot)
        out_name = name[: -len(".in")] + ".out"
        payload = json.dumps({"ranked": ranked}, separators=(",", ":"))
        with open(os.path.join(output_dir, out_name), "w", encoding="utf-8") as fh:
            fh.write(payload + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
