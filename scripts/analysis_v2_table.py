"""Study v2, analysis step 1: one row per run, descriptive only (no comparisons, no tests).

Reads results_v2/ (and results_v2_reeval/ for deviation 5) and writes
    results_v2_analysis/runs_v2.csv       125 learning runs (5 arms x 5 worlds x seeds 1-5)
    results_v2_analysis/baselines_v2.csv  30 baseline evaluations (H and H_noisy s1-5 per world)
It never modifies the result folders. Run from the repository root:
    python3 scripts/analysis_v2_table.py
"""
import csv
import json
import os
import sys
from collections import Counter

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "dqn_comparison"))
from dqn_comparison.metrics_v2 import e_star_from_csv  # noqa: E402

RES, REEVAL, OUT = (os.path.join(REPO, d) for d in ("results_v2", "results_v2_reeval", "results_v2_analysis"))
WORLDS = ["2", "3", "4s", "4", "6"]
ARMS = ["dqn", "ddqn", "d3qn", "rainbow", "rainbow_g"]
SEEDS = [1, 2, 3, 4, 5]
N_FINAL = 40                       # 5 poses x 4 goals x 2 repeats
HOSTS = {"homayun-System-Product-Name": "labpc", "shahed-Aspire-A715-79G": "laptop"}
OUTCOMES = ["goal_reached", "collision_warning", "no_progress", "timeout"]


def final_eval_summary(path):
    """Counts of each outcome and simulated seconds per step in a final-evaluation CSV."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    c = Counter(r["outcome"] for r in rows)
    unknown = set(c) - set(OUTCOMES)
    if unknown:
        raise ValueError(f"{path}: unknown outcomes {unknown}")
    sim = sum(float(r["t_end"]) - float(r["t_start"]) for r in rows)
    steps = sum(int(r["steps"]) for r in rows)
    return {"n": len(rows), "success": c["goal_reached"], "collision": c["collision_warning"],
            "no_progress": c["no_progress"], "timeout": c["timeout"], "s_per_step": round(sim / steps, 3)}


def planned_machines():
    with open(os.path.join(REPO, "scripts", "main_runs_v2.csv")) as f:
        return {r["run_name"]: r["machine"] for r in csv.DictReader(f)}


def run_rows():
    planned = planned_machines()
    rows = []
    for world in WORLDS:
        for arm in ARMS:
            for seed in SEEDS:
                name = f"w{world}_{arm}_s{seed}"
                d = os.path.join(RES, name)
                with open(os.path.join(d, f"{name}_run_meta.json")) as f:
                    meta = json.load(f)
                assert meta["status"] == "completed" and meta["episodes_completed"] == meta["episodes"], name
                e, censored = e_star_from_csv(os.path.join(d, f"{name}_evals.csv"), meta["episodes"], meta["eval_every"])
                orig = final_eval_summary(os.path.join(d, f"{name}_final_eval.csv"))
                re_path = os.path.join(REEVAL, name, f"{name}_final_eval.csv")
                used, source = orig, "original"
                if os.path.exists(re_path):          # deviation 5: the repeated evaluation replaces the original
                    used, source = final_eval_summary(re_path), "reeval_dev5"
                assert used["n"] == N_FINAL, name
                rows.append({
                    "run": name, "world": world, "arm": arm, "seed": seed,
                    "machine": HOSTS[meta["hostname"]], "planned_machine": planned[name],
                    "e_star": e, "censored": int(censored),
                    "final_success": used["success"], "final_collision": used["collision"],
                    "final_no_progress": used["no_progress"], "final_timeout": used["timeout"], "final_n": used["n"],
                    "final_s_per_step": used["s_per_step"], "final_source": source,
                    "orig_final_success": orig["success"], "orig_final_s_per_step": orig["s_per_step"],
                    "wall_time_h": meta["wall_time_h"],
                })
    return rows


def baseline_rows():
    rows = []
    for world in WORLDS:
        for kind, seed in [("H", "")] + [("H_noisy", s) for s in SEEDS]:
            name = f"w{world}_heuristic" + (f"_noisy_s{seed}" if seed else "")
            s = final_eval_summary(os.path.join(RES, name, f"{name}_final_eval.csv"))
            assert s["n"] == N_FINAL, name
            rows.append({"run": name, "world": world, "baseline": kind, "seed": seed,
                         "final_success": s["success"], "final_collision": s["collision"],
                         "final_no_progress": s["no_progress"], "final_timeout": s["timeout"],
                         "final_n": s["n"], "final_s_per_step": s["s_per_step"]})
    return rows


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    runs, base = run_rows(), baseline_rows()
    assert len(runs) == 125 and len(base) == 30
    write(os.path.join(OUT, "runs_v2.csv"), runs)
    write(os.path.join(OUT, "baselines_v2.csv"), base)
    print(f"wrote {len(runs)} runs and {len(base)} baselines to {OUT}")
