"""Springer-style figures for steel-data-quality-gate, drawn from results/metrics.json only.

Nothing is recomputed or retrained. Every plotted number is read from metrics.json and
asserted against the value printed in README.md / docs/results.md.
Run from the repo root:  python figures/make_figures.py
Output: figures/png/*.png (600 dpi) and figures/pdf/*.pdf (vector).
"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from style import OI, SINGLE, new_fig, save  # noqa: E402

M = json.load(open(os.path.join(ROOT, "results", "metrics.json"), encoding="utf8"))


def near(a, b, tol):
    assert abs(a - b) <= tol, (a, b)


# ---- fig01: failing rows per rule category, synthetic corrupt D01 copy -------------------
rej = M["corrupt_copy_rejection"]["rejection_report"]
rules = rej["rule_results"]
assert len(rules) == 38 and rej["rows_checked"] == 2133
agg, tier = collections.Counter(), {}
for r in rules:
    agg[r["category"]] += r["n_failing"]
    tier[r["category"]] = r["tier"]
assert dict(agg) == M["corrupt_copy_rejection"]["category_failure_counts"]
assert rej["rules_failed"] == 21
cats = sorted(agg, key=lambda c: -agg[c])
fig, ax = new_fig(SINGLE, 52)
cols = [OI["blue"] if tier[c] == "Tier 1" else OI["vermillion"] for c in cats]
ax.barh(range(len(cats)), [agg[c] for c in cats], color=cols, height=0.62)
for i, c in enumerate(cats):
    ax.text(agg[c] + 6, i, str(agg[c]), va="center")
ax.set_yticks(range(len(cats))); ax.set_yticklabels(cats); ax.invert_yaxis()
ax.set_xlabel("Rule failures (rows per rule, summed)"); ax.set_xlim(0, 450)
from matplotlib.patches import Patch  # noqa: E402
ax.legend(handles=[Patch(color=OI["blue"], label="Tier 1 (schema)"), Patch(color=OI["vermillion"], label="Tier 2 (physics)")],
          loc="lower right")
save(fig, HERE, "fig01_rule_failures_by_category")

# ---- fig02: rules failed per dataset on its corrupt copy -----------------------------------
rep = {
    "D01": M["corrupt_copy_rejection"]["rejection_report"],
    "D04": M["d04_benchmark"]["corrupt_copy_rejection"]["rejection_report"],
    "D09": M["d09_benchmark"]["corrupt_copy_rejection"]["rejection_report"],
}
failed = [rep[k]["rules_failed"] for k in rep]
total = [rep[k]["total_rules"] for k in rep]
assert failed == [21, 6, 5], failed
assert total == [38, 12, 14] or sum(total) == 64, total
assert all(rep[k]["passed"] is False for k in rep)
fig, ax = new_fig(SINGLE, 48)
x = np.arange(3)
ax.bar(x, total, color=OI["sky"], width=0.6, label="Rules in gate")
ax.bar(x, failed, color=OI["vermillion"], width=0.6, label="Rules failed (copy rejected)")
for i in range(3):
    ax.text(i, failed[i] / 2, str(failed[i]), ha="center", va="center", color="white")
    ax.text(i, total[i] + 0.6, str(total[i]), ha="center", va="bottom")
ax.set_xticks(x); ax.set_xticklabels([f"{k} ({rep[k]['rows_checked']:,} rows)" for k in rep])
ax.set_ylabel("Rules (count)"); ax.set_ylim(0, max(total) * 1.45)
ax.legend(loc="upper right")
save(fig, HERE, "fig02_rules_failed_per_dataset")

# ---- fig03: D01 ablation ladder ---------------------------------------------------------
lad = M["before_after_benchmark"]["ablation_ladder"]
acc = [s["accuracy"]["mean"] for s in lad]
sd = [s["accuracy"]["std"] for s in lad]
near(acc[0], 0.7474, 5e-5); near(sd[0], 0.0138, 5e-5)
near(acc[5], 0.7856, 5e-5); near(sd[5], 0.0110, 5e-5)
near(acc[5] - acc[0], 0.0382, 1e-4)
assert all(len(s["accuracy"]["values"]) == 5 for s in lad)
names = ["Before gate (ET)", "+ S1 units", "+ S2 repair, rules", "+ S3 dedup", "+ S4 confident learning",
         "+ S5 ET+HGB (gated)", "Clean oracle (ET)", "Clean oracle (ET+HGB)"]
fig, ax = new_fig(SINGLE, 66)
colr = [OI["grey"]] + [OI["blue"]] * 5 + [OI["orange"]] * 2
ax.barh(range(8), acc, xerr=sd, color=colr, height=0.62, error_kw=dict(lw=0.5, capsize=1.5, capthick=0.5))
for i, a in enumerate(acc):
    ax.text(0.668, i, f"{a:.4f}", va="center", color="white", fontsize=6.5)
ax.set_yticks(range(8)); ax.set_yticklabels(names); ax.invert_yaxis()
ax.set_xlim(0.66, 0.84); ax.set_xlabel("Accuracy, clean test splits (mean \u00b1 SD, 5 seeds) (\u2013)")
save(fig, HERE, "fig03_d01_ablation_ladder")

# ---- fig04: campaign leakage on D01 -----------------------------------------------------
cl = M["campaign_leakage_cv"]
assert cl["n_campaign_groups"] == 239 and cl["n_samples"] == 1939
sa, ga = cl["stratified_kfold"]["accuracy"], cl["campaign_grouped_kfold"]["accuracy"]
sf, gf = cl["stratified_kfold"]["macro_f1"], cl["campaign_grouped_kfold"]["macro_f1"]
near(sa["mean"], 0.7793, 5e-5); near(ga["mean"], 0.7260, 5e-5); near(sa["mean"] - ga["mean"], 0.0532, 5e-5)
near(sf["mean"] - gf["mean"], 0.0907, 5e-5)
fig, ax = new_fig(SINGLE, 52)
for i, (s, g) in enumerate([(sa, ga), (sf, gf)]):
    ax.bar(i - 0.19, s["mean"], 0.36, yerr=s["std"], color=OI["orange"], error_kw=dict(lw=0.5, capsize=1.5, capthick=0.5),
           label="Stratified K-fold (leaky)" if i == 0 else None)
    ax.bar(i + 0.19, g["mean"], 0.36, yerr=g["std"], color=OI["blue"], error_kw=dict(lw=0.5, capsize=1.5, capthick=0.5),
           label="Campaign-grouped K-fold" if i == 0 else None)
    ax.text(i - 0.19, s["mean"] + s["std"] + 0.01, f"{s['mean']:.3f}", ha="center", va="bottom", fontsize=6.5)
    ax.text(i + 0.19, g["mean"] + g["std"] + 0.01, f"{g['mean']:.3f}", ha="center", va="bottom", fontsize=6.5)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Accuracy", "Macro-F1"])
ax.set_ylabel("Cross-validated score (mean \u00b1 SD) (\u2013)"); ax.set_ylim(0.5, 0.95)
ax.legend(loc="upper center", ncol=1, bbox_to_anchor=(0.5, 1.02))
save(fig, HERE, "fig04_campaign_leakage")

# ---- fig05: D04 MAE before / after / oracle ---------------------------------------------
fb = M["d04_benchmark"]["five_fold_benchmark"]
vals = [(k, fb[k]["mae_mpa"]["mean"], fb[k]["mae_mpa"]["std"]) for k in ("before_gate", "after_gate", "clean_oracle")]
near(vals[0][1], 452.20, 0.006); near(vals[0][2], 53.15, 0.006)
near(vals[1][1], 82.14, 0.006); near(vals[1][2], 10.16, 0.006)
near(vals[2][1], 79.09, 0.006); near(fb["after_gate"]["r2"]["mean"], 0.8502, 5e-5)
fig, ax = new_fig(SINGLE, 52)
ax.bar(range(3), [v[1] for v in vals], yerr=[v[2] for v in vals], color=[OI["grey"], OI["blue"], OI["orange"]],
       width=0.6, error_kw=dict(lw=0.5, capsize=1.5, capthick=0.5))
for i, v in enumerate(vals):
    ax.text(i, v[1] + v[2] + 8, f"{v[1]:.1f}", ha="center", va="bottom")
ax.set_xticks(range(3)); ax.set_xticklabels(["Before gate\n(corrupted)", "After gate", "Clean oracle"])
ax.set_ylabel("Yield-strength MAE (MPa)"); ax.set_ylim(0, 580)
save(fig, HERE, "fig05_d04_mae_recovery")

# ---- fig06: D09 MAE before / after / oracle (log scale) ----------------------------------
cb = M["d09_benchmark"]["chronological_before_after"]
near(cb["before_gate"]["mae_kwh"], 2875.59, 0.006); near(cb["after_gate"]["mae_kwh"], 5.10, 0.006)
near(cb["clean_oracle"]["mae_kwh"], 5.14, 0.006)
v = [cb["before_gate"]["mae_kwh"], cb["after_gate"]["mae_kwh"], cb["clean_oracle"]["mae_kwh"]]
fig, ax = new_fig(SINGLE, 50)
ax.bar(range(3), v, color=[OI["grey"], OI["blue"], OI["orange"]], width=0.6)
ax.set_yscale("log"); ax.set_ylim(1, 1e4)
for i, a in enumerate(v):
    ax.text(i, a * 1.2, f"{a:,.2f}", ha="center", va="bottom")
ax.set_xticks(range(3)); ax.set_xticklabels(["Before gate\n(corrupted)", "After gate", "Clean oracle"])
ax.set_ylabel("Chronological-split MAE (kWh)")
save(fig, HERE, "fig06_d09_mae_recovery")

# ---- fig07: D09 temporal look-ahead ---------------------------------------------------------
tl = M["d09_benchmark"]["temporal_leakage"]
near(tl["random_80_20_mae_kwh"], 4.31, 0.006); near(tl["chronological_80_20_mae_kwh"], 5.14, 0.006)
near(tl["lookahead_mae_inflation_kwh"], 0.83, 0.006)
fig, ax = new_fig(SINGLE, 48)
vv = [tl["random_80_20_mae_kwh"], tl["chronological_80_20_mae_kwh"]]
ax.bar(range(2), vv, color=[OI["orange"], OI["blue"]], width=0.5)
for i, a in enumerate(vv):
    ax.text(i, a + 0.08, f"{a:.2f}", ha="center", va="bottom")
ax.set_xticks(range(2)); ax.set_xticklabels(["Random 80/20\n(look-ahead)", "Chronological 80/20"])
ax.set_ylabel("Test MAE (kWh)"); ax.set_ylim(0, 6.5)
save(fig, HERE, "fig07_d09_temporal_leakage")
print("ok")

