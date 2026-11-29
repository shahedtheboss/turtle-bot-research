"""Study v2, analysis steps 2-3: descriptive statistics and the pre-registered comparisons.

Input:  results_v2_analysis/runs_v2.csv, baselines_v2.csv (from scripts/analysis_v2_table.py)
Output: results_v2_analysis/
    descriptive_v2.csv   per world x arm: E* median, IQM, bootstrap 95% CI of the IQM, censored count,
                         final success pooled over seeds with Wilson 95% CI, per-seed min/max, collisions
    baselines_summary_v2.csv  per world: H, H_noisy pooled success/collision with Wilson CI
    pairwise_v2.csv      per world, every pair of arms: VD A, mean paired difference, exact sign-flip p, Holm p
                         (all 5 seeds; plus the deviation 5 sensitivity analysis: world 6 without seed 3)
    ranks_v2.csv         arm ranks per world by median E* and each arm's median E* over worlds
Pre-registration: docs/v2_preregistration.md, "Analysis plan". Decision 2026-11-29: plan kept unchanged.
"""
import csv
import os
import sys
from itertools import combinations

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "dqn_comparison"))
from dqn_comparison.stats import (bootstrap_ci, exact_perm_test_paired, holm, iqm,  # noqa: E402
                                  vargha_delaney_a, wilson)

OUT = os.path.join(REPO, "results_v2_analysis")
WORLDS = ["2", "3", "4s", "4", "6"]
ARMS = ["dqn", "ddqn", "d3qn", "rainbow", "rainbow_g"]


def load(name):
    with open(os.path.join(OUT, name)) as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def by_seed(runs, world, arm, drop_seeds=()):
    """{seed: row} for one world and arm."""
    return {int(r["seed"]): r for r in runs
            if r["world"] == world and r["arm"] == arm and int(r["seed"]) not in drop_seeds}


def descriptive(runs):
    out = []
    for w in WORLDS:
        for a in ARMS:
            rs = list(by_seed(runs, w, a).values())
            e = [int(r["e_star"]) for r in rs]
            k = sum(int(r["final_success"]) for r in rs)
            n = sum(int(r["final_n"]) for r in rs)
            col = sum(int(r["final_collision"]) for r in rs)
            lo, hi = bootstrap_ci(e, stat=iqm)
            wl, wh = wilson(k, n)
            cl, ch = wilson(col, n)
            per_seed = [int(r["final_success"]) / int(r["final_n"]) for r in rs]
            out.append({"world": w, "arm": a, "n_seeds": len(rs),
                        "e_star_values": " ".join(map(str, sorted(e))),
                        "e_star_median": float(np.median(e)), "e_star_iqm": round(iqm(e), 1),
                        "e_star_iqm_ci_lo": round(lo, 1), "e_star_iqm_ci_hi": round(hi, 1),
                        "censored": sum(int(r["censored"]) for r in rs),
                        "success_k": k, "success_n": n, "success_rate": round(k / n, 3),
                        "success_wilson_lo": round(wl, 3), "success_wilson_hi": round(wh, 3),
                        "success_seed_min": round(min(per_seed), 3), "success_seed_max": round(max(per_seed), 3),
                        "collision_rate": round(col / n, 3),
                        "collision_wilson_lo": round(cl, 3), "collision_wilson_hi": round(ch, 3)})
    return out


def baseline_summary(base):
    out = []
    for w in WORLDS:
        for kind in ("H", "H_noisy"):
            rs = [r for r in base if r["world"] == w and r["baseline"] == kind]
            k = sum(int(r["final_success"]) for r in rs)
            n = sum(int(r["final_n"]) for r in rs)
            col = sum(int(r["final_collision"]) for r in rs)
            wl, wh = wilson(k, n)
            out.append({"world": w, "baseline": kind, "n_evals": len(rs), "success_k": k, "success_n": n,
                        "success_rate": round(k / n, 3), "success_wilson_lo": round(wl, 3),
                        "success_wilson_hi": round(wh, 3), "collision_rate": round(col / n, 3)})
    return out


def pairwise(runs, world, drop_seeds=(), label="all seeds"):
    """All 10 arm pairs in one world, paired by seed. d = E*(y) - E*(x) > 0 means x learns sooner."""
    rows = []
    for x, y in combinations(ARMS, 2):
        sx, sy = by_seed(runs, world, x, drop_seeds), by_seed(runs, world, y, drop_seeds)
        seeds = sorted(set(sx) & set(sy))
        ex = [int(sx[s]["e_star"]) for s in seeds]
        ey = [int(sy[s]["e_star"]) for s in seeds]
        mean_d, p1, p2 = exact_perm_test_paired(ex, ey)
        rows.append({"world": world, "analysis": label, "x": x, "y": y, "n_pairs": len(seeds),
                     "x_e_star": " ".join(map(str, ex)), "y_e_star": " ".join(map(str, ey)),
                     "vd_a_x_sooner": round(vargha_delaney_a(ex, ey), 3),
                     "mean_diff_y_minus_x": round(mean_d, 1),
                     "p_two_sided": round(p2, 4), "min_possible_p": round(2 / 2 ** len(seeds), 4)})
    adj = holm([r["p_two_sided"] for r in rows])
    for r, p in zip(rows, adj):
        r["p_holm"] = round(p, 4)
    return rows


def ranks(desc):
    """Rank arms per world by median E* (1 = learns soonest; ties get the average rank)."""
    out = []
    for w in WORLDS:
        d = {r["arm"]: r["e_star_median"] for r in desc if r["world"] == w}
        vals = sorted(d.values())
        for a in ARMS:
            pos = [i + 1 for i, v in enumerate(vals) if v == d[a]]
            out.append({"world": w, "arm": a, "e_star_median": d[a], "rank": sum(pos) / len(pos)})
    for a in ARMS:
        meds = [r["e_star_median"] for r in desc if r["arm"] == a]
        rk = [r["rank"] for r in out if r["arm"] == a]
        out.append({"world": "all (median over worlds)", "arm": a, "e_star_median": float(np.median(meds)),
                    "rank": float(np.mean(rk))})
    return out


if __name__ == "__main__":
    runs, base = load("runs_v2.csv"), load("baselines_v2.csv")
    desc = descriptive(runs)
    pw = [r for w in WORLDS for r in pairwise(runs, w)]
    pw += pairwise(runs, "6", drop_seeds=(3,), label="sensitivity: world 6 without seed 3 (deviation 5)")
    write("descriptive_v2.csv", desc)
    write("baselines_summary_v2.csv", baseline_summary(base))
    write("pairwise_v2.csv", pw)
    write("ranks_v2.csv", ranks(desc))
    print("wrote descriptive_v2.csv, baselines_summary_v2.csv, pairwise_v2.csv, ranks_v2.csv")
