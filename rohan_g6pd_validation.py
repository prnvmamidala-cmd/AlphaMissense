"""
Independent reproduction of the G6PD swap-rule result.

Author: Rohan Samdadiya
Date:   December 2026

Purpose
-------
Reproduce the headline G6PD numbers from the frozen export without reusing any
of the project's own analysis code, so that the result rests on two independent
implementations rather than one.

Reproduces
----------
    activity threshold   0.765441741820269   (434 synonymous controls, ddof=0)
    eligible pool        N = 4504 variants across 481 residues, k = 451
    AM_topk panel        H = 442, D = 101
    swap panel           H = 442, D = 108
    the 8 swaps          re-derived from the rule, not read from the log

How to run
----------
    cd extension_and_final_synopsys_2026_12
    python3 rohan_g6pd_validation.py

Every check is an assertion. The script stops at the first number that does not
reproduce and names it. Finishing means every check passed.

Note on the sealed data: this script reads only G6PD files. It never opens
anything under outcomes_sealed_vkorc1/.
"""

import json
import os
import re

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# paths, all in one place
# ----------------------------------------------------------------------------
RANKING   = "data/external_ranking/ranking_input_G6PD.csv"
ACTIVITY  = "extension_2026_12/data/G6PD_activity_00001266-a-1_public_refetch.csv"
SWAPTABLE = "extension_2026_12/outputs/C1_g6pd_swap_table.csv"
FROZEN    = "results/external_frozen/FROZEN_selections_G6PD_GCK.csv"
SWAPLOG   = "results/external_frozen/FROZEN_swap_logs_G6PD_GCK.csv"
RANKINFO  = "results/external_frozen/ranking_input_info.json"
PRIMARY   = "results/g6pd_unmasked/G6PD_PRIMARY_RESULT.json"

GAP_LIMIT = 2.0     # percentile points
BUDGET    = 0.10    # follow-up budget as a fraction of the eligible pool

n_checks = 0


def ok(msg):
    """Record a passed check."""
    global n_checks
    n_checks += 1
    print(f"  [{n_checks:2d}] {msg}")


def section(title):
    print(f"\n{title}")
    print("-" * len(title))


# ============================================================================
section("1. Input files")
# ============================================================================
for p in (RANKING, ACTIVITY, SWAPTABLE, FROZEN, SWAPLOG, RANKINFO, PRIMARY):
    assert os.path.exists(p), f"missing input file: {p}  (run from the export root)"
ok("all 7 input files present")


# ============================================================================
section("2. The eligible pool")
# ============================================================================
r = pd.read_csv(RANKING)
assert len(r) == 9676, f"expected 9,676 rows in the ranking input, got {len(r)}"

# in_pool should be exactly the two stated conditions and nothing else
rebuilt = r["abundance_eligible"] & r["has_activity"]
assert (r["in_pool"] == rebuilt).all(), \
    "in_pool is not exactly (abundance_eligible & has_activity) on every row"
ok("in_pool == abundance_eligible & has_activity on all 9,676 rows")

pool = r[r["in_pool"]].copy()
N = len(pool)
k = int(np.ceil(BUDGET * N))
assert N == 4504, f"expected N = 4504, got {N}"
assert pool["pos"].nunique() == 481, f"expected 481 residues, got {pool['pos'].nunique()}"
assert k == 451, f"expected k = 451, got {k}"
ok(f"N = {N} eligible variants across {pool['pos'].nunique()} residues, k = {k}")


# ============================================================================
section("3. The abundance eligibility rule on record")
# ============================================================================
info = json.load(open(RANKINFO))
g6pd_info = [x for x in info if x["gene"] == "G6PD"][0]
assert abs(g6pd_info["threshold"] - 0.8814013215905239) < 1e-12
assert g6pd_info["n_synonymous_used"] == 489
ok(f"recorded rule: {g6pd_info['eligibility']}")
ok(f"recorded threshold {g6pd_info['threshold']} from {g6pd_info['n_synonymous_used']} synonymous")

# NOTE: this is read, not recomputed. The synonymous abundance scores it was
# derived from are not in this export, so the rule cannot be verified here.
# See DISCREPANCIES.md, note 4.


# ============================================================================
section("4. Ranking and percentiles")
# ============================================================================
# Two different rank conventions are in play and they are NOT interchangeable.
#   averaged ranks -> percentiles, used by the gap test; ties share a value
#   ordinal ranks  -> ordering, used to pick what to remove; ties get their own
#                     integer, broken by row order in the input file
# See DISCREPANCIES.md, note 3.

pool["rank_avg"] = pool["am"].rank(ascending=False, method="average")
pool["pct"] = (N - pool["rank_avg"]) / (N - 1) * 100
pct = dict(zip(pool["variant_id"], pool["pct"]))

ordinal = (pool.assign(file_order=np.arange(len(pool)))
               .sort_values(["am", "file_order"], ascending=[False, True]))
ordinal["rank_ord"] = np.arange(1, len(ordinal) + 1)
rank_ord = dict(zip(ordinal["variant_id"], ordinal["rank_ord"]))
by_rank = list(ordinal["variant_id"])
ok("built averaged-rank percentiles and ordinal ranks")


# ============================================================================
section("5. Cross-check against the frozen swap log")
# ============================================================================
log = pd.read_csv(SWAPLOG)
log = log[(log["gene"] == "G6PD") & (log["frac"] == BUDGET)]
assert len(log) == 9, f"expected 9 logged steps, got {len(log)}"
executed = log[log["executed"]]
assert len(executed) == 8, f"expected 8 executed swaps, got {len(executed)}"

# every logged percentile must reproduce from our own ranking
pairs = (list(zip(log["removed"], log["removed_pct"]))
         + list(zip(log["added"], log["added_pct"])))
bad = [(v, p, pct[v]) for v, p in pairs if abs(pct[v] - p) > 1e-9]
assert not bad, f"{len(bad)} logged percentiles do not reproduce: {bad[:3]}"
ok(f"all {len(pairs)} logged percentile values reproduce to 1e-9")

# and every logged rank must reproduce from the ordinal ranking
rank_pairs = (list(zip(log["removed"], log["removed_rank"]))
              + list(zip(log["added"], log["added_rank"])))
bad_r = [(v, p, rank_ord[v]) for v, p in rank_pairs if rank_ord[v] != p]
assert not bad_r, f"{len(bad_r)} logged ranks do not reproduce: {bad_r[:3]}"
ok(f"all {len(rank_pairs)} logged rank values reproduce exactly")

gaps = [round(x, 3) for x in log["gap"]]
assert all(gp <= GAP_LIMIT for gp in gaps[:8]), "an executed swap exceeded the gap limit"
assert gaps[8] > GAP_LIMIT, "the 9th step should have been blocked by the gap test"
ok(f"8 swaps within the {GAP_LIMIT}-point gap; the 9th at {gaps[8]} halts the rule")


# ============================================================================
section("6. The activity threshold")
# ============================================================================
a = pd.read_csv(ACTIVITY)
assert len(a) == 10675, f"expected 10,675 activity rows, got {len(a)}"
hp = a["hgvs_pro"].astype(str)

syn_all = a[hp.str.endswith("=") & (hp != "p.=")]
assert len(syn_all) == 489, f"expected 489 synonymous rows, got {len(syn_all)}"

syn = syn_all[syn_all["score"].notna()]
assert len(syn) == 434, f"expected 434 synonymous rows with scores, got {len(syn)}"
ok(f"{len(syn_all)} synonymous rows, {len(syn)} with a score "
   f"({len(syn_all) - len(syn)} blank; see DISCREPANCIES.md note 1)")

thr = syn["score"].mean() - 3 * syn["score"].std(ddof=0)
assert abs(thr - 0.765441741820269) < 1e-12, f"threshold is {thr!r}"
ok(f"activity threshold {thr:.15f}  (ddof=0, population SD)")

# the other convention, recorded for the write-up but not used
thr_sample = syn["score"].mean() - 3 * syn["score"].std(ddof=1)
ok(f"ddof=1 would give {thr_sample:.15f}  (not used; see DISCREPANCIES.md note 2)")


# ============================================================================
section("7. Decoding variant names")
# ============================================================================
AA = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q",
      "Glu": "E", "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K",
      "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W",
      "Tyr": "Y", "Val": "V"}


def to_id(hgvs):
    """p.Lys47Ile -> G6PD:p.K47I. Returns None for anything that is not a
    single missense change, including nonsense variants (p.Trp28Ter), whose
    'Ter' is not an amino acid and is absent from AA."""
    m = re.match(r"p\.([A-Za-z]{3})(\d+)([A-Za-z]{3})$", str(hgvs))
    if not m:
        return None
    ref, alt = AA.get(m.group(1)), AA.get(m.group(3))
    if ref is None or alt is None:
        return None
    return "G6PD:p." + ref + m.group(2) + alt


assert to_id("p.Lys47Ile") == "G6PD:p.K47I"
assert to_id("p.Trp28Ter") is None
a["variant_id"] = hp.map(to_id)

act = (a.dropna(subset=["variant_id", "score"])
         .drop_duplicates("variant_id")
         .set_index("variant_id")["score"])
assert len(act) == 8217, f"expected 8,217 decoded variants with scores, got {len(act)}"
ok(f"decoded {len(act)} missense variants with activity scores")


# ============================================================================
section("8. Hits and hit residues in the baseline panel")
# ============================================================================
pos_of = dict(zip(pool["variant_id"], pool["pos"]))


def HD(variant_ids):
    """(H, D): hits among the selected variants, and the distinct residues
    those hits sit on. A residue counts once however many of its variants hit."""
    vids = list(variant_ids)
    scores = pd.Series(vids).map(act)
    is_hit = scores < thr
    hit_residues = {pos_of[v] for v, h in zip(vids, is_hit) if h}
    return int(is_hit.sum()), len(hit_residues)


f = pd.read_csv(FROZEN)
f = f[(f["gene"] == "G6PD") & (f["frac"] == BUDGET)]
topk = f[f["strategy"] == "AM_topk"]
assert len(topk) == k, f"AM_topk should hold {k} variants, holds {len(topk)}"

H_top, D_top = HD(topk["variant_id"])
assert (H_top, D_top) == (442, 101), f"expected H=442 D=101, got H={H_top} D={D_top}"
ok(f"AM_topk: H = {H_top}, D = {D_top}")


# ============================================================================
section("9. Rebuilding the baseline panel independently")
# ============================================================================
mine = set(pool.sort_values(["am", "variant_id"], ascending=[False, True])
               .head(k)["variant_id"])
diff = mine ^ set(topk["variant_id"])
assert not diff, f"{len(diff)} variants differ between my top-{k} and the frozen panel"
ok(f"my own top-{k} by AlphaMissense matches the frozen AM_topk exactly")


# ============================================================================
section("10. Applying the logged swaps")
# ============================================================================
panel = set(topk["variant_id"])
for _, row in executed.iterrows():
    panel.discard(row["removed"])
    panel.add(row["added"])

frozen_swap = set(f[f["strategy"] == "swap_rule_gap2_cap20pct"]["variant_id"])
assert panel == frozen_swap, "applying the logged swaps does not give the frozen swap panel"
H_sw, D_sw = HD(panel)
assert (H_sw, D_sw) == (442, 108), f"expected H=442 D=108, got H={H_sw} D={D_sw}"
ok("applying the 8 logged swaps reproduces the frozen swap panel")
ok(f"swap panel: H = {H_sw}, D = {D_sw}   (dD = +{D_sw - D_top}, dH = {H_sw - H_top})")


# ============================================================================
section("11. Re-deriving the swaps from the rule itself")
# ============================================================================
# Step 10 took the swaps as given. This re-implements the rule and asks whether
# it would choose them:
#   out: lowest-ranked selected variant whose residue has another selected variant
#   in : highest-ranked variant at a residue with no selected variant
#   stop when the percentile gap between the two exceeds GAP_LIMIT, or at the cap

panel2, derived = set(topk["variant_id"]), []
while len(derived) < k // 5:                       # cap = 20% of the panel
    counts = {}
    for v in panel2:
        counts[pos_of[v]] = counts.get(pos_of[v], 0) + 1

    removable = [v for v in panel2 if counts[pos_of[v]] > 1]
    addable = [v for v in by_rank if v not in panel2 and pos_of[v] not in counts]
    if not removable or not addable:
        break

    out_v = max(removable, key=lambda v: rank_ord[v])   # lowest-ranked redundant
    in_v = addable[0]                                   # highest-ranked new residue
    if pct[out_v] - pct[in_v] > GAP_LIMIT:
        break

    panel2.discard(out_v)
    panel2.add(in_v)
    derived.append((out_v, in_v))

logged_seq = list(zip(executed["removed"], executed["added"]))
assert len(derived) == 8, f"the rule derived {len(derived)} swaps, expected 8"
assert derived == logged_seq, (
    "derived swap sequence differs from the log:\n"
    + "\n".join(f"  step {i+1}: mine {d[0]} -> {d[1]}   log {t[0]} -> {t[1]}"
                for i, (d, t) in enumerate(zip(derived, logged_seq)) if d != t))
assert panel2 == frozen_swap
ok("the rule, re-implemented from scratch, derives the same 8 swaps in the same order")
ok("and arrives at the same final panel")


# ============================================================================
section("12. All eight frozen strategies")
# ============================================================================
EXPECTED = {
    "AM_topk":                       (442, 101),
    "swap_rule_gap2_cap20pct":       (442, 108),
    "ablation_no_gap_rule_cap_kept": (430, 173),
    "ablation_no_cap_gap_kept":      (442, 108),
    "ablation_cap_zero":             (442, 101),
    "original_strict_spread":        (269, 269),
    "BLOSUM62_topk":                 (232, 118),
    "BLOSUM62_swap_rule":            (228, 172),
}
print(f"  {'strategy':32s} {'H':>5s} {'D':>5s}")
for strategy in f["strategy"].unique():
    got = HD(f[f["strategy"] == strategy]["variant_id"])
    assert got == EXPECTED[strategy], f"{strategy}: expected {EXPECTED[strategy]}, got {got}"
    print(f"  {strategy:32s} {got[0]:5d} {got[1]:5d}")
ok(f"all {len(EXPECTED)} strategies reproduce")

# The no-gap ablation reaches D = 173 while keeping 430/442 = 97.3% of hits,
# which also satisfies the joint criterion. See DISCREPANCIES.md, note 5.


# ============================================================================
section("13. The per-swap audit")
# ============================================================================
sw = pd.read_csv(SWAPTABLE)
assert len(sw) == 8, f"expected 8 audited swaps, got {len(sw)}"

mismatches = [(row[side + "_variant"], row[side + "_hit"])
              for _, row in sw.iterrows() for side in ("out", "in")
              if bool(act[row[side + "_variant"]] < thr) != bool(row[side + "_hit"])]
assert not mismatches, f"hit status disagrees for: {mismatches}"
ok("all 16 swap variants' hit statuses recompute correctly")

assert sw["out_hit"].sum() == 7 and sw["in_hit"].sum() == 7
assert not sw["out_residue_lost_last_hit"].any()
ok("7 hits out, 7 hits in; no residue lost its last hit")

nonzero = sw[sw["dH"] != 0]
assert len(nonzero) == 2, f"expected 2 swaps to move H, got {len(nonzero)}"
assert set(nonzero["step"]) == {2, 5}
ok("H is unchanged because step 2 (+1) and step 5 (-1) cancel")


# ============================================================================
section("14. Against the project's recorded result")
# ============================================================================
p = json.load(open(PRIMARY))["primary"]
for field, mine_val in [("k", k), ("swaps", len(derived)),
                        ("D_top", D_top), ("D_swap", D_sw), ("dD", D_sw - D_top),
                        ("H_top", H_top), ("H_swap", H_sw)]:
    assert p[field] == mine_val, f"{field}: recorded {p[field]}, computed {mine_val}"
ok("k, swaps, D_top, D_swap, dD, H_top and H_swap all agree")

assert p["joint_criterion_holds"] is True
ok(f"recorded 95% bounds: dD [{p['dD_lo']}, {p['dD_hi']}], "
   f"retention margin low {p['dH90_lo']:.1f} (not recomputed here)")


# ============================================================================
print(f"\n{'=' * 70}")
print(f"All {n_checks} checks passed.")
print("5 notes recorded in DISCREPANCIES.md: blank synonymous scores, the ddof")
print("convention, AlphaMissense tie-breaking, the one threshold that cannot be")
print("recomputed from this export, and the no-gap ablation.")
print("=" * 70)
