"""Consolidated numbers for the 2026-11-27 talk: results/talk_numbers.md, results/talk_numbers.json, results/talk_figs/*.png.

VAL only (n = 1288 videos, 4 clips, T = 32, stride 2); everything is computed from saved predictions and saved JSON files
(no training, no TEST: the TEST rows quote the 2026-10-31 first look as published in README.md, nothing is recomputed).
Statistics as in analysis_plan.md: per-video |error| averaged over seeds, paired difference, bootstrap over videos
(10,000 resamples, seed 0). p values are uncorrected unless the row says Holm. Aggregates only, no per-video numbers.
Usage: talk_numbers.py
"""
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiac import config  # noqa: E402
from scripts.task3_schedule import MR as PRE, paired, preds  # noqa: E402

R_DIR = config.RESULTS
FIG = R_DIR / "talk_figs"
S3, S5 = (0, 1, 2), (0, 1, 2, 3, 4)
SNAP = ["snap0_c4", "snap1_c4", "snap2_c4"]
MARGIN = 0.10

# model key -> (run config, label, parameters)
M = {"sync": ("sync_fx_l3s32", "sync, 3 layers", 2287090), "bigru": ("bigru_drop1", "tuned BiGRU, 3 layers", 1742593),
     "mamba": ("mamba_ind2", "tuned Mamba, 2 layers", 1729025), "bigru5": ("bigru_l5_drop1", "matched BiGRU, 5 layers", 2335489),
     "mamba3": ("mamba_l3_ind2", "matched Mamba, 3 layers", 2167041)}
SR = {"sync_fixed": ("pe3_sync_novol_fixed_ema", "sync (fixed clock)", 1153698), "sync_hr": ("pe3_sync_novol_ema", "sync (HR clock)", 1153697),
      "mamba_tuned": ("pe3_mamba_ind2_ema", "tuned Mamba", 1139201), "bigru_tuned": ("pe3_bigru_drop1_ema", "tuned BiGRU", 1152769),
      "panecho_tf": ("panecho_tune_s3_lr0.0003", "PanEcho Transformer, fine-tuned", 14187265)}
# rule -> (run tag, prediction tags, schedule, checkpoint rule)
R = {"R40-best": ("ema_hub", [""], "40-epoch cosine", "best epoch picked on VAL"),
     "R40-last": ("ema_hub", ["last_c4"], "40-epoch cosine", "end-of-schedule EMA weights"),
     "R20-last": ("ema20_hub", ["last_c4"], "20-epoch cosine", "end-of-schedule EMA weights"),
     "CYC-snap": ("cyc3_hub", SNAP, "21 epochs = 3 cosine cycles of 7", "mean prediction of the 3 cycle-end EMA weights"),
     "CYC-last": ("cyc3_hub", ["snap2_c4"], "21 epochs = 3 cosine cycles of 7", "last cycle-end EMA weights")}
TF_LAST = "panecho_tune_s3_lr0.0003_rerun_last"


def have(run):
    return (R_DIR / run / "val_preds_T32.npz").exists()


def e_multi(m, rule, seeds):
    tag, pt = R[rule][0], R[rule][1]
    out = []
    for s in seeds:
        p, y = preds(f"{PRE}_{M[m][0]}_{tag}_s{s}", pt)
        out.append(np.abs(p - y))
    return out


def e_single(m, rule, seeds=S3):
    """rule: 'best' or 'last'. The Transformer's last-epoch predictions exist only as the retrained runs."""
    base = SR[m][0]
    out = []
    for s in seeds:
        if rule == "last" and m == "panecho_tf":
            p, y = preds(f"{TF_LAST}_s{s}", [""])
        else:
            p, y = preds(f"{base}_s{s}", ["" if rule == "best" else "last_c4"])
        out.append(np.abs(p - y))
    return out


def ci90(d):
    idx = np.random.default_rng(0).integers(0, len(d), size=(10000, len(d)))
    return [float(x) for x in np.percentile(d[idx].mean(1), [5, 95])]


def stats(d, margin=None):
    r = paired(d)
    r["n"] = len(d)
    if margin is not None:
        r["ci90"] = ci90(d)
        r["tost"] = bool(r["ci90"][0] > -margin and r["ci90"][1] < margin)
    return r


def pf(p):
    return "< 0.0002" if p < 0.0002 else f"{p:.4f}" if p < 0.001 else f"{p:.3f}"


def ci(c):
    return f"[{c[0]:+.3f}, {c[1]:+.3f}]"


def sg(x):
    """Signed number; four decimals when three would show 0.000."""
    return f"{x:+.4f}" if abs(x) < 0.001 else f"{x:+.3f}"


def nm(m):
    return f"{M[m][1]} ({M[m][2]:,} params)"


def ns(m):
    return f"{SR[m][1]} ({SR[m][2]:,} params)"


class Doc:
    def __init__(self):
        self.out, self.rows, self.n_id = [], [], 0

    def p(self, *lines):
        self.out.extend(lines)

    def table(self, head, rows):
        self.p("| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|")
        for r in rows:
            self.p("| " + " | ".join(str(x) for x in r) + " |")
        self.p("")

    def pairs(self, rows):
        """rows: (id, what, model text, input, loss, schedule, checkpoint, seeds, n, stat dict, corrected, note)."""
        self.table(["ID", "Comparison (first − second)", "Input", "Loss", "Schedule", "Checkpoint rule", "Seeds", "n", "ΔMAE (EF points)", "95% CI",
                    "p", "p corrected?"], rows)
        self.rows.extend(rows)


def pair_row(doc, what, a, b, inp, loss, sched, rule, seeds, n, st, corr="no", tost=False):
    doc.n_id += 1
    rid = f"N{doc.n_id}"
    val = sg(st["dMAE"])
    if tost:
        val += f"<br>90% CI {ci(st['ci90'])}, TOST ±0.10: {'pass' if st['tost'] else 'FAIL'}"
    return (rid, f"{what}<br>{a} − {b}", inp, loss, sched, rule, seeds, n, val, ci(st["ci95"]), pf(st["p"]), corr)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    mt = lambda t: re.sub(r"(?<![\w.])-(?=\d)", "−", t)
    head = json.load(open(R_DIR / "headline_val.json"))
    r20 = json.load(open(R_DIR / "r20_primary_val.json"))
    eq = json.load(open(R_DIR / "equivalence_val.json"))
    bench = eq["bench_T32"]
    n = int(len(preds(f"{PRE}_{M['sync'][0]}_ema_hub_s0", [""])[1]))
    assert n == 1288
    tf2 = have(f"{TF_LAST}_s2") and have(f"{TF_LAST}_s0") and have(f"{TF_LAST}_s1")
    tf_logdiff = []
    if tf2:
        for s in S3:
            a, b = ([v["val_MAE"] for v in json.load(open(R_DIR / f"{x}_s{s}" / "eval_VAL.json"))["log"]] for x in (TF_LAST, SR["panecho_tf"][0]))
            tf_logdiff.append(max(abs(i - j) for i, j in zip(a, b)) if len(a) == len(b) else float("inf"))
        tf2 = max(tf_logdiff) <= 1e-4
    matched5 = all((R_DIR / f"{PRE}_{M[m][0]}_ema20_hub_s{s}" / "val_preds_T32_last_c4.npz").exists()
                   for m in ("bigru5", "mamba3") for s in (3, 4))
    t10p = R_DIR / "r20_seeds10_val.json"                       # written once by r20_seeds10.py --final (A14)
    T10 = json.load(open(t10p)) if t10p.exists() else None
    ALL10, NEW5, OLD5 = "all seeds (primary, A14)", "seeds 5-9 only (never seen before)", "seeds 0-4 (already reported)"
    if T10:
        T10["wording_branch"] = T10["wording_branch"].replace("<=", "≤").replace("->", "→").replace("p x 3", "p × 3")
    J = {"generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "n_VAL": n, "transformer_third_seed_landed": tf2, "matched_5_seeds": matched5,
         "ten_seed_extension_landed": T10 is not None}
    D = Doc()
    MRI, SRI = "multi-rate", "single-rate"
    HUB, MSE = "Huber (δ 0.25)", "MSE"
    err = {}                        # (model, rule) -> per-seed error arrays, seeds 0-2
    for m in ("sync", "bigru", "mamba"):
        for r in R:
            err[(m, r)] = e_multi(m, r, S3)
    err5 = {(m, r): e_multi(m, r, S5) for m in ("sync", "bigru", "mamba") for r in ("R20-last", "CYC-snap")}
    mae = {k: np.array([x.mean() for x in v]) for k, v in err.items()}
    mae5 = {k: np.array([x.mean() for x in v]) for k, v in err5.items()}

    D.p("# Talk numbers (2026-11-27)", "",
        f"Generated by `work/scripts/talk_numbers.py` on {J['generated']} from saved predictions. **Every number below is validation "
        f"(VAL, n = {n} videos, 4 clips per video, T = 32, stride 2) unless the row says TEST.** MAE is in EF points, lower is better. "
        "Lower ΔMAE favours the first model named. Statistics: per-video absolute error averaged over seeds, paired difference, bootstrap over "
        "videos (10,000 resamples). Seeds are treated as fixed, so the intervals do not include seed-to-seed variation in the model. "
        "p values are uncorrected unless the row says Holm.", "",
        f"**Queue 12 status:** PanEcho Transformer third seed: {'landed' if tf2 else 'NOT landed'}. Capacity-matched baselines at 5 seeds: "
        f"{'landed' if matched5 else 'NOT landed (3 seeds only)'}. R20-last extension to 10 seeds (A14): "
        f"{'landed, K = ' + str(T10['K']) if T10 else 'NOT landed (runs pending)'}. "
        + ("" if tf2 else "Until it lands, the efficiency comparison is a footnote (rule 4, prompt Entry 5) and there is no Figure 3."), "")

    # ---- 0 glossary
    D.p("## 0. Models and rules (read this before quoting a number)", "")
    D.table(["Model", "Parameters", "Input", "Loss", "Role"], [
        ("**sync, 3 layers** (final model)", f"{M['sync'][2]:,}", MRI, HUB, "the model the talk is about"),
        ("tuned BiGRU, 3 layers", f"{M['bigru'][2]:,}", MRI, HUB, "tuned baseline"),
        ("tuned Mamba, 2 layers (bidirectional)", f"{M['mamba'][2]:,}", MRI, HUB, "tuned baseline"),
        ("matched BiGRU, 5 layers", f"{M['bigru5'][2]:,}", MRI, HUB, "capacity-matched baseline"),
        ("matched Mamba, 3 layers (bidirectional)", f"{M['mamba3'][2]:,}", MRI, HUB, "capacity-matched baseline"),
        ("sync, fixed clock (smaller variant)", f"{SR['sync_fixed'][2]:,}", SRI, MSE, "efficiency comparison only"),
        ("tuned BiGRU / tuned Mamba (smaller variants)", f"{SR['bigru_tuned'][2]:,} / {SR['mamba_tuned'][2]:,}", SRI, MSE, "efficiency comparison only"),
        ("PanEcho Transformer, fine-tuned on our protocol", f"{SR['panecho_tf'][2]:,}", SRI, MSE, "efficiency comparison only"),
    ])
    D.table(["Rule", "Schedule", "Which weights", "Uses VAL to pick an epoch?"], [
        (k, v[2], v[3], "yes (optimistic)" if k == "R40-best" else "no") for k, v in R.items()])
    D.p("The single-rate models were trained only with the 40-epoch cosine schedule; their two rules are best epoch (picked on VAL) and end of schedule.", "")

    # ---- A MAE tables
    D.p("## 1. MAE by model and rule (multi-rate, Huber, seed means)", "",
        "Seeds 0–2 for all rows; R20-last and CYC-snap also have 5 seeds (0–4, in section 3); the seed count was fixed before seeds 3–4 ran, but R20-last itself is a late amendment (A10), chosen after seeing seeds 0–2 of all five rules.", "")
    rows = []
    for m in ("sync", "bigru", "mamba"):
        for r in R:
            v = mae[(m, r)]
            rows.append((nm(m), MRI, HUB, R[r][2], R[r][3], "0, 1, 2", n, f"{v.mean():.3f}", "/".join(f"{x:.3f}" for x in v), f"{v.std(ddof=1):.3f}"))
    D.table(["Model (params)", "Input", "Loss", "Schedule", "Checkpoint rule", "Seeds", "n", "MAE (seed mean)", "Per seed", "SD over seeds"], rows)
    best_by_rule = {r: min(("sync", "bigru", "mamba"), key=lambda m: mae[(m, r)].mean()) for r in R}
    D.p("**Best single model, by rule (point estimates).** The lowest MAE is a different model under different rules, which is an instance of the finding. "
        "The last column is best minus runner-up, uncorrected; a best chosen by looking is not a test.", "")
    brow = []
    for lab, seedset, table, rules in (("seeds 0–2", S3, err, list(R)), ("seeds 0–4", S5, err5, ["R20-last", "CYC-snap"])):
        for r in rules:
            o = sorted(("sync", "bigru", "mamba"), key=lambda m: np.mean([x.mean() for x in table[(m, r)]]))
            dd = stats(np.mean([x - z for x, z in zip(table[(o[0], r)], table[(o[1], r)])], 0))
            brow.append((r, lab, f"{nm(o[0])}: {np.mean([x.mean() for x in table[(o[0], r)]]):.3f}", f"{nm(o[1])}: {np.mean([x.mean() for x in table[(o[1], r)]]):.3f}",
                         f"{sg(dd['dMAE'])} {ci(dd['ci95'])}, p {pf(dd['p'])}"))
    D.table(["Rule", "Seeds", "Best (MAE)", "Runner-up (MAE)", "Best − runner-up [95% CI], p"], brow)
    J["best_single_model_by_rule_seeds0_2"] = best_by_rule

    # ---- B finding 1
    D.p("## 2. Checkpoint-rule sensitivity (the lead finding)", "",
        "The same nine 40-epoch runs (3 models × 3 seeds), read at two checkpoints (R40-best, R40-last).", "")
    prow = []
    sw = {}
    for m in ("sync", "bigru", "mamba"):
        st = stats(np.mean([a - b for a, b in zip(err[(m, "R40-last")], err[(m, "R40-best")])], 0))
        sw[m] = st
        prow.append(pair_row(D, f"Swing of {nm(m).split(' (')[0]}", f"R40-last (end of schedule) of {nm(m)}", f"R40-best (epoch picked on VAL) of {nm(m)}", MRI, HUB, "40-epoch cosine",
                             "end-of-schedule minus best epoch", "0–2", n, st))
    gap = {r: stats(np.mean([a - b for a, b in zip(err[("sync", r)], err[("bigru", r)])], 0)) for r in R}
    shift = np.mean([(a - b) - (c - d) for a, b, c, d in zip(err[("sync", "R40-last")], err[("bigru", "R40-last")],
                                                            err[("sync", "R40-best")], err[("bigru", "R40-best")])], 0)
    st = stats(shift)
    prow.append(pair_row(D, "Change of the sync − BiGRU gap", f"gap at R40-last ({gap['R40-last']['dMAE']:+.3f})",
                         f"gap at R40-best ({gap['R40-best']['dMAE']:+.3f}), both {nm('sync')} − {nm('bigru')}", MRI, HUB, "40-epoch cosine",
                         "end-of-schedule vs best epoch", "0–2", n, st))
    gap_shift = st
    ds = stats(np.mean([(a - b) - (c - d) for a, b, c, d in zip(err[("sync", "R40-last")], err[("sync", "R40-best")],
                                                              err[("mamba", "R40-last")], err[("mamba", "R40-best")])], 0))
    prow.append(pair_row(D, "Swing of sync minus swing of Mamba", f"swing of {nm('sync')}", f"swing of {nm('mamba')}", MRI, HUB, "40-epoch cosine",
                         "end-of-schedule minus best epoch", "0–2", n, ds))
    D.pairs(prow)
    J["swing_multi_rate"] = {m: sw[m] for m in sw}
    J["gap_shift_R40last_minus_R40best"] = gap_shift
    J["swing_sync_minus_mamba"] = ds

    D.p("**Single-rate counter-example** (40-epoch cosine, MSE, seeds 0–2, end of schedule minus best epoch; smaller models, not the 2.29M model):", "")
    sing = []
    ssw = {}
    for m in SR:
        if m == "panecho_tf" and not tf2:
            lg = {s: [x["val_MAE"] for x in json.load(open(R_DIR / f"{SR[m][0]}_s{s}" / "eval_VAL.json"))["log"]] for s in S3}
            ssw[m] = float(np.mean([v[-1] - min(v) for v in lg.values()]))
            sing.append((ns(m), SRI, MSE, "40-epoch cosine", f"{np.mean([min(v) for v in lg.values()]):.3f} → {np.mean([v[-1] for v in lg.values()]):.3f} (mean of the epoch logs)",
                         f"{ssw[m]:+.3f} (no interval: epoch-log means)"))
            continue
        st = stats(np.mean([a - b for a, b in zip(e_single(m, "last"), e_single(m, "best"))], 0))
        sing.append((ns(m), SRI, MSE, "40-epoch cosine", f"{np.mean([x.mean() for x in e_single(m, 'best')]):.3f} → {np.mean([x.mean() for x in e_single(m, 'last')]):.3f}",
                     f"{st['dMAE']:+.3f} {ci(st['ci95'])}"))
        ssw[m] = st["dMAE"]
    D.table(["Model (params)", "Input", "Loss", "Schedule", "MAE best epoch → end of schedule", "Swing (last − best) [95% CI]"], sing)
    # ratio of the gap shift to the gaps measured
    g5 = r20["gaps"]["bigru"]["dMAE"]
    cm = json.load(open(R_DIR / "capacity_match_val.json"))
    mgap = cm["rules"]["R20-last"]["pairs"]["sync - bigru 5L (matched)"]["dMAE"]
    gaps = {f"{r} (seeds 0–2)": gap[r]["dMAE"] for r in R}
    gaps["R20-last (seeds 0–4)"] = g5
    gaps["R20-last, matched BiGRU (seeds 0–2)"] = mgap
    if matched5:
        gaps["R20-last, matched BiGRU (seeds 0–4)"] = float(np.mean([x - z for x, z in zip(e_multi("sync", "R20-last", S5), e_multi("bigru5", "R20-last", S5))]))
    if T10:
        gaps[f"R20-last ({T10['K']} seeds)"] = T10[ALL10]["sync_minus_bigru"]["dMAE"]
    ratio = sorted(abs(gap_shift["dMAE"]) / abs(v) for v in gaps.values())
    J["sync_minus_bigru_gaps"] = gaps
    J["gap_shift_over_abs_gap_range"] = [float(ratio[0]), float(ratio[-1])]
    D.p(f"The gap shift ({gap_shift['dMAE']:+.3f}) is **{ratio[0]:.1f} to {ratio[-1]:.1f} times** the size of the sync − BiGRU gaps measured at a single rule "
        "(absolute values " + ", ".join(f"{abs(v):.3f} ({k})" for k, v in gaps.items()) + "). These are our own sync − BiGRU gaps; "
        "no paper other than ours was measured. The sync − Mamba gaps are smaller (section 4), so a ratio against those would be larger.", "")
    D.p("![fig1](talk_figs/fig1_checkpoint_rule_swing.png)", "")

    # ---- C primary arm
    D.p("## 3. Primary arm: R20-last, 5 seeds (seeds 0–4), and CYC-snap, 5 seeds", "")
    D.p("The primary arm was chosen by the user after seeing seeds 0–2 of all five arms (amendment A10); the 5-seed membership was fixed before seeds 3–4 existed.", "")
    rows = []
    for r in ("R20-last", "CYC-snap"):
        for m in ("sync", "bigru", "mamba"):
            v = mae5[(m, r)]
            rows.append((nm(m), MRI, HUB, R[r][2], R[r][3], "0–4", n, f"{v.mean():.3f}", "/".join(f"{x:.3f}" for x in v), f"{v.std(ddof=1):.3f}"))
    D.table(["Model (params)", "Input", "Loss", "Schedule", "Checkpoint rule", "Seeds", "n", "MAE (seed mean)", "Per seed", "SD over seeds"], rows)
    prow = []
    out5 = {}
    for r in ("R20-last", "CYC-snap"):
        for b in ("bigru", "mamba"):
            st = stats(np.mean([a - c for a, c in zip(err5[("sync", r)], err5[(b, r)])], 0), MARGIN)
            out5[(r, b)] = st
            prow.append(pair_row(D, f"{r}, 5 seeds", nm("sync"), nm(b), MRI, HUB, R[r][2], R[r][3], "0–4", n, st, tost=(b == "mamba")))
    D.pairs(prow)
    J["R20_last_5seed"] = {b: out5[("R20-last", b)] for b in ("bigru", "mamba")}
    J["CYC_snap_5seed"] = {b: out5[("CYC-snap", b)] for b in ("bigru", "mamba")}
    fr = r20["fresh_seeds_only"]
    prow = []
    for b in ("bigru", "mamba"):
        st = {"dMAE": fr[b]["dMAE"], "ci95": fr[b]["ci95"], "p": fr[b]["p"]}
        prow.append(pair_row(D, "Seeds 3 and 4 only (post hoc: not seen when the arm was chosen)", nm("sync"), nm(b), MRI, HUB, R["R20-last"][2], R["R20-last"][3], "3, 4", n, st))
    D.pairs(prow)
    D.p("Per-seed sync − BiGRU at R20-last, seeds 0–4: " + " / ".join(f"{x:+.3f}" for x in (mae5[('sync', 'R20-last')] - mae5[('bigru', 'R20-last')])) +
        ". Pre-set decision rule (prompt entry 3, branch B): 5-seed gap −0.063 lies between −0.05 and −0.07 and the CI crosses 0 → **B2: "
        "ahead of tuned BiGRU, not significant at 5 seeds**. Report as \"ahead by 0.063 points, 95% CI [−0.139, +0.012]: the data allow sync to be up to 0.14 better or 0.01 worse\". "
        "Not a win and not a null result.", "")
    # penalties
    prow = []
    for lab, r in (("BiGRU cost of the R20-last arm vs its own R40-last", "R20-last"), ("BiGRU cost of the CYC-snap arm vs its own R40-last", "CYC-snap")):
        st = stats(np.mean([a - b for a, b in zip(err[("bigru", r)], err[("bigru", "R40-last")])], 0))
        prow.append(pair_row(D, lab, f"{nm('bigru')} at {r}", f"{nm('bigru')} at R40-last", MRI, HUB, f"{R[r][2]} vs 40-epoch cosine",
                             f"{R[r][3]} vs end-of-schedule EMA weights", "0–2", n, st))
    D.pairs(prow)
    D.p("![fig2](talk_figs/fig2_r20_last_5seeds.png)", "")

    # ---- C2 ten seeds (A14)
    D.p("## 3b. R20-last extended to 10 seeds (fixed N, analysed once; amendment A14)", "")
    if T10:
        K10, seeds10 = T10["K"], T10["seeds_used"]
        lab10 = f"{seeds10[0]}–{seeds10[-1]}" if seeds10 == list(range(seeds10[0], seeds10[-1] + 1)) else ", ".join(map(str, seeds10))
        for b in ("bigru", "mamba"):                              # the 5-seed block must reproduce section 3
            assert abs(T10[OLD5][f"sync_minus_{b}"]["dMAE"] - out5[("R20-last", b)]["dMAE"]) < 1e-9
        a10b, a10m = T10[ALL10]["sync_minus_bigru"], T10[ALL10]["sync_minus_mamba"]
        n10b, n10m = T10[NEW5]["sync_minus_bigru"], T10[NEW5]["sync_minus_mamba"]
        D.p("**What was fixed and what was not.** N = 10 was fixed, and no seed 5–9 number was seen before the single analysis. The extension was decided **after** the 3-seed (−0.084, p 0.037) and "
            "5-seed (−0.063, p 0.102) results had been read, so it is a second extension made after a non-significant result, not a decision made before seeing any result. "
            "The last p column multiplies by the three looks (K = 3, 5, 10); seeds 5–9 alone are the only seeds nobody had seen when it was decided.", "")
        if T10["missing_runs"]:
            D.p(f"**Runs that failed twice and are left out:** {', '.join(T10['missing_runs'])}. K = {K10}.", "")
        rows = []
        for lab, key in (("0–4", OLD5), (lab10, ALL10), ("5–9", NEW5)):
            q = T10[key]
            sl = lab if key != NEW5 else ", ".join(map(str, q["seeds"]))
            for m in ("sync", "bigru", "mamba"):
                rows.append((nm(m), MRI, HUB, R["R20-last"][2], R["R20-last"][3], sl, n, f"{q['MAE_mean'][m]:.3f}", "/".join(f"{x:.3f}" for x in q["MAE_per_seed"][m]), f"{q['MAE_sd'][m]:.3f}"))
        D.table(["Model (params)", "Input", "Loss", "Schedule", "Checkpoint rule", "Seeds", "n", "MAE (seed mean)", "Per seed", "SD over seeds"], rows)
        rows = []
        for what, key in (("5 seeds (0–4), as in section 3", OLD5), (f"**{K10} seeds ({lab10}), analysis fixed in advance (A14)**", ALL10), ("seeds 5–9 only (never seen before)", NEW5)):
            q = T10[key]
            for b in ("bigru", "mamba"):
                x = q[f"sync_minus_{b}"]
                D.n_id += 1
                val = sg(x["dMAE"]) + (f"<br>90% CI {ci(x['ci90'])}, TOST ±0.10: {'pass' if x['tost_0.10'] else 'FAIL'}" if b == "mamba" else "")
                rows.append((f"N{D.n_id}", f"R20-last, {what}<br>{nm('sync')} − {nm(b)}", MRI, HUB, R["R20-last"][2], R["R20-last"][3], len(q["seeds"]), n, val, ci(x["ci95"]),
                             pf(x["p"]), pf(x["p_x3_looks"]) if x["p_x3_looks"] < 1 else "1", ci(x["two_way"]["ci95"]), f"{x['n_seeds_sync_lower']}/{len(q['seeds'])}"))
        D.table(["ID", "Comparison (first − second)", "Input", "Loss", "Schedule", "Checkpoint rule", "Seeds (count)", "n", "ΔMAE (EF points)", "95% CI (videos resampled)", "p (uncorrected)",
                 "p × 3 looks", "95% CI (videos and seeds resampled)", "Seeds where sync is lower"], rows)
        D.p(f"**Pre-decided wording (A14):** {T10['wording_branch']}.", "",
            f"Per-seed sync − BiGRU, seeds {lab10}: " + " / ".join(f"{x:+.3f}" for x in a10b["per_seed"]) + ".", "",
            f"Where the uncertainty comes from (sync − BiGRU, {K10} seeds): standard error {a10b['se']:.3f} from the sample of {n} videos, {a10b['seed_se']:.3f} from seeds. More seeds hardly shrink the first one "
            f"(it was {T10[OLD5]['sync_minus_bigru']['se']:.3f} at 5 seeds). Seeds 5–9 are new training seeds evaluated on the same {n} videos: "
            "they replicate the result across training randomness, not across data.", "")
        D.p("![fig4](talk_figs/fig4_r20_last_10seeds.png)", "")
        J["R20_last_10seed"] = {k: T10[k] for k in (OLD5, ALL10, NEW5)}
        J["R20_last_10seed_wording"] = T10["wording_branch"]
    else:
        D.p("The 15 runs (seeds 5–9) are pending; no number from them has been read. Until they land, the 5-seed result in section 3 is the one to quote.", "")

    # ---- D five rules
    D.p("## 4. The five-rule table (seeds 0–2)", "")
    prow = []
    hj = head["rules"]
    for b in ("bigru", "mamba"):
        for r in R:
            st = stats(np.mean([a - c for a, c in zip(err[("sync", r)], err[(b, r)])], 0), MARGIN)
            holm = hj[r][f"sync_vs_{b}"]["p_holm5"]
            prow.append(pair_row(D, f"{r}", nm("sync"), nm(b), MRI, HUB, R[r][2], R[r][3], "0–2", n, st, tost=(b == "mamba"),
                                 corr=f"Holm over the 5 rules: {holm:.3f}" if b == "bigru" else "no"))
    D.pairs(prow)
    D.p("Holm is over the five sync − BiGRU tests; the sync − Mamba p values are uncorrected. R20-last was not pre-registered as an independent test: it is one of the five and was chosen after seeing them.", "")

    # ---- E capacity match
    D.p("## 5. Capacity-matched baselines (3 seeds pre-registered in A9" + ("; 5 seeds at R20-last as a declared extension)" if matched5 else ")"), "")
    prow = []
    res5 = {}
    for r in ("R20-last", "R40-last"):
        for a, b in (("sync", "bigru5"), ("sync", "mamba3"), ("sync", "bigru"), ("sync", "mamba"), ("bigru5", "bigru"), ("mamba3", "mamba")):
            st = stats(np.mean([x - z for x, z in zip(e_multi(a, r, S3), e_multi(b, r, S3))], 0), MARGIN)
            prow.append(pair_row(D, f"{r}" + (" (baseline layers effect)" if a in ("bigru5", "mamba3") else ""), nm(a), nm(b), MRI, HUB, R[r][2], R[r][3], "0–2", n, st,
                                 tost=(b in ("mamba3", "mamba") and a == "sync")))
    D.pairs(prow)
    best_own = cm["sync_R20_vs_own_best"]
    prow = []
    for lab, b in (("matched BiGRU at its own best end-of-schedule rule", "bigru 5L (matched)"), ("tuned BiGRU at its own best end-of-schedule rule", "bigru 3L (tuned, current)")):
        x = best_own[b]
        prow.append((f"N{D.n_id + 1}", f"sync R20-last vs {lab} ({x['rule']})<br>{nm('sync')} − {nm('bigru5') if '5L' in b else nm('bigru')}", MRI, HUB,
                     f"20-epoch cosine (sync) / {R[x['rule']][2]} (BiGRU)", "end-of-schedule EMA weights", "0–2", n, f"{x['dMAE']:+.3f}", ci(x["ci95"]), pf(x["p"]), "no"))
        D.n_id += 1
    D.pairs(prow)
    if matched5:
        prow = []
        for b in ("bigru5", "mamba3"):
            st = stats(np.mean([x - z for x, z in zip(e_multi("sync", "R20-last", S5), e_multi(b, "R20-last", S5))], 0), MARGIN)
            res5[b] = st
            prow.append(pair_row(D, "R20-last, 5 seeds (declared extension, A11; not the headline)", nm("sync"), nm(b), MRI, HUB, R["R20-last"][2], R["R20-last"][3], "0–4", n, st, tost=(b == "mamba3")))
        for a, b in (("bigru5", "bigru"), ("mamba3", "mamba")):
            st = stats(np.mean([x - z for x, z in zip(e_multi(a, "R20-last", S5), e_multi(b, "R20-last", S5))], 0), MARGIN)
            res5[f"{a}-{b}"] = st
            prow.append(pair_row(D, "R20-last, 5 seeds (baseline layers effect)", nm(a), nm(b), MRI, HUB, R["R20-last"][2], R["R20-last"][3], "0–4", n, st))
        D.p("5-seed matched comparison (seeds 3–4 added after the 3-seed result; the 3-seed result is the pre-registered one):", "")
        D.pairs(prow)
        D.p("Per-seed sync − matched BiGRU at R20-last, seeds 0–4: " + " / ".join(f"{np.mean(x - z):+.3f}" for x, z in zip(e_multi("sync", "R20-last", S5), e_multi("bigru5", "R20-last", S5))) +
            ". Seed-mean MAE, seeds 0–4: " + "; ".join(f"{nm(m)} {np.mean([x.mean() for x in e_multi(m, 'R20-last', S5)]):.3f}" for m in ("sync", "bigru5", "mamba3")) + ".", "")
        J["matched_5seed"] = res5
    D.p("**Equivalence to Mamba (TOST, ±0.10): which Mamba, which rule.** Only the rows marked yes are matched-size comparisons.", "")
    er = []
    def eq_row(rule, bl, seeds, lab, matched):
        st_ = stats(np.mean([x - z for x, z in zip(e_multi("sync", rule, seeds), e_multi(bl, rule, seeds))], 0), MARGIN)
        er.append((rule, nm(bl), f"{M['sync'][2]:,} vs {M[bl][2]:,}", "yes" if matched else "no", lab, f"{st_['dMAE']:+.3f}", ci(st_["ci90"]), "pass" if st_["tost"] else "FAIL"))
    for rule in R:
        eq_row(rule, "mamba", S3, "0–2", False)
    eq_row("R20-last", "mamba", S5, "0–4", False)
    eq_row("CYC-snap", "mamba", S5, "0–4", False)
    eq_row("R20-last", "mamba3", S3, "0–2", True)
    eq_row("R40-last", "mamba3", S3, "0–2", True)
    if matched5:
        eq_row("R20-last", "mamba3", S5, "0–4", True)
    D.table(["Rule", "Mamba compared with", "sync vs Mamba params", "Matched size?", "Seeds", "sync − Mamba ΔMAE", "90% CI", "TOST ±0.10"], er)
    D.p("All rows: multi-rate, Huber (δ 0.25), n = 1288, schedules and checkpoint rules as in section 0; uncorrected. Under R40-best and the two CYC rules the Mamba compared is the 2-layer 1.73M model, so those are not matched-size comparisons.", "")
    D.p("Branch A (entry 3) gives the 3-seed matched gap as the headline; branch B at 5 seeds (tuned BiGRU) gives B2. By rule F (the option that makes sync look worse), **B2 governs the wording; the matched "
        "result is shown beside it and no slide says sync is significantly ahead of BiGRU.** The matched BiGRU is the weaker of the two BiGRUs at R20-last, so beating it is a lower bar.", "")

    # ---- F ensembles
    D.p("## 6. Equal-size ensembles (prediction averaging; members seeds 0 to K−1, fixed in advance, never by score)", "")
    prow = []
    for r, key in (("R20-last", "r20"), ("CYC-snap", "cyc")):
        for k in (3, 5):
            src = r20["ensembles"][str(k)] if key == "r20" else head["ensembles"][str(k)]
            row = [f"{r}, K = {k}"]
            for m in ("sync", "bigru", "mamba"):
                row.append(f"{src['MAE'][m]:.3f}")
            for b in ("bigru", "mamba"):
                x = src[f"sync_vs_{b}"]
                row.append(f"{x['dMAE']:+.3f} {ci(x['ci95'])}, p {pf(x['p'])}")
            prow.append(tuple(row))
    D.table(["Arm, members", f"sync ({M['sync'][2]:,})", f"tuned BiGRU ({M['bigru'][2]:,})", f"tuned Mamba ({M['mamba'][2]:,})", "sync − BiGRU [95% CI], p", "sync − Mamba [95% CI], p"],
            prow)
    D.p(f"All rows: {MRI} input, {HUB}, n = {n}, seeds 0 to K−1; R20-last = 20-epoch cosine, end-of-schedule weights; CYC-snap = 3 cosine cycles of 7, mean of the 3 cycle-end EMA weights. Uncorrected. "
        "Show both differences in one line: sync − BiGRU is in favour of sync, sync − Mamba is not significant. The sync ensemble is not the best ensemble.", "")
    J["ensembles_R20_K5"] = r20["ensembles"]["5"]
    if T10:
        e10 = T10["ensembles"][str(T10["K"])]
        D.p(f"R20-last, K = {T10['K']} members (seeds {lab10}, fixed by A14): MAE sync {e10['MAE']['sync']:.3f}, tuned BiGRU {e10['MAE']['bigru']:.3f}, tuned Mamba {e10['MAE']['mamba']:.3f}; "
            f"sync − BiGRU {e10['sync_minus_bigru']['dMAE']:+.3f} {ci(e10['sync_minus_bigru']['ci95'])}, p {pf(e10['sync_minus_bigru']['p'])}; "
            f"sync − Mamba {e10['sync_minus_mamba']['dMAE']:+.3f} {ci(e10['sync_minus_mamba']['ci95'])}, p {pf(e10['sync_minus_mamba']['p'])} (uncorrected, same labels as the table).", "")
        J["ensembles_R20_K10"] = e10

    # ---- G single-rate and PanEcho
    D.p("## 7. Single-rate models (1.15M) and the PanEcho Transformer (14.19M): the efficiency comparison", "")
    bench_rows = [(ns("sync_fixed"), SRI, f"{bench['sync_fixed']['params']:,}", f"{bench['sync_fixed']['gflops']:.4f}"),
                  (ns("mamba_tuned"), SRI, f"{bench['mamba']['params']:,}", f"{bench['mamba']['gflops']:.4f}"),
                  (ns("bigru_tuned"), SRI, f"{bench['bigru']['params']:,}", f"{bench['bigru']['gflops']:.4f}"),
                  (ns("panecho_tf"), SRI, f"{bench['panecho_tf']['params']:,}", f"{bench['panecho_tf']['gflops']:.4f}")]
    D.table(["Model", "Input", "Parameters (heads only)", "GFLOP per clip (T = 32, heads only, encoder excluded)"], bench_rows)
    rp = bench["panecho_tf"]["params"] / bench["sync_fixed"]["params"]
    rf = bench["panecho_tf"]["gflops"] / bench["sync_fixed"]["gflops"]
    rm = bench["sync_fixed"]["params"] / bench["mamba"]["params"], bench["sync_fixed"]["gflops"] / bench["mamba"]["gflops"]
    D.p(f"The single-rate sync has {rp:.1f}× fewer parameters and {rf:.1f}× fewer FLOPs than the PanEcho Transformer (heads, frozen encoder excluded for both). It has {rm[0]:.3f}× the parameters and "
        f"{rm[1]:.3f}× the FLOPs of the tuned Mamba, so no efficiency claim exists against Mamba.", "")
    prow = []
    def sp(a, b, rule_a, rule_b):
        ea, eb = e_single(a, rule_a), e_single(b, rule_b)
        return np.mean([x - z for x, z in zip(ea, eb)], 0)
    specs = [("best epoch vs best epoch (VAL-selected, optimistic)", "best", "best"), ("end of schedule vs end of schedule", "last", "last")]
    for lab, ra, rb in specs:
        for b in ("mamba_tuned", "bigru_tuned"):
            st = stats(sp("sync_fixed", b, ra, rb), MARGIN)
            prow.append(pair_row(D, lab, ns("sync_fixed"), ns(b), SRI, MSE, "40-epoch cosine", lab, "0–2", n, st, tost=True))
        if ra == "best" or tf2:
            st = stats(sp("sync_fixed", "panecho_tf", ra, rb), MARGIN)
            prow.append(pair_row(D, lab, ns("sync_fixed"), ns("panecho_tf"), SRI, MSE, "40-epoch cosine", lab, "0–2", n, st))
            if ra == "last":
                J["sync_fixed_minus_tf_last_paired"] = st
            for b in ("mamba_tuned", "bigru_tuned"):          # the baselines against the same Transformer, same rule
                st = stats(sp(b, "panecho_tf", ra, rb), MARGIN)
                prow.append(pair_row(D, lab, ns(b), ns("panecho_tf"), SRI, MSE, "40-epoch cosine", lab, "0–2", n, st))
                J[f"{b}_minus_tf_{ra}"] = st
    st_mix = stats(sp("sync_fixed", "panecho_tf", "last", "best"), MARGIN)
    prow.append(pair_row(D, "mixed: our end of schedule vs the Transformer's best epoch (conservative for us, two rules)", ns("sync_fixed"), ns("panecho_tf"), SRI, MSE, "40-epoch cosine",
                         "end of schedule vs best epoch", "0–2", n, st_mix))
    D.pairs(prow)
    if tf2:
        D.p(f"Transformer retrain reproduces the reported run (largest per-epoch VAL MAE log difference per seed: {', '.join(f'{x:.1e}' for x in tf_logdiff)}).", "",
            "![fig3](talk_figs/fig3_efficiency.png)", "")
    else:
        tl = {s: json.load(open(R_DIR / f"{SR['panecho_tf'][0]}_s{s}" / "eval_VAL.json"))["log"][-1]["val_MAE"] for s in S3}
        D.p(f"End of schedule vs end of schedule for the PanEcho Transformer is **not yet a paired number**: its last-epoch predictions were not saved. Mean of its last-epoch logs {np.mean(list(tl.values())):.3f}, "
            f"against {np.mean([x.mean() for x in e_single('sync_fixed', 'last')]):.3f} for sync_fixed: difference of means {np.mean([x.mean() for x in e_single('sync_fixed', 'last')]) - np.mean(list(tl.values())):+.3f}, no interval. "
            "Do not quote a 2-seed Transformer result.", "")
    # identity (best epoch)
    ide = [np.abs(np.subtract(*preds(f"pe3_identity_ema_s{s}", [""]))) for s in S3]
    sf = e_single("sync_fixed", "best")
    st = stats(np.mean([a - b for a, b in zip(sf, ide)], 0))
    D.p(f"**Removing the temporal block** (identity head, single-rate, MSE, 40-epoch cosine, best epoch on VAL, seeds 0–2, n = {n}): identity {np.mean([x.mean() for x in ide]):.3f}, sync_fixed ({SR['sync_fixed'][2]:,} params) "
        f"{np.mean([x.mean() for x in sf]):.3f}, difference {st['dMAE']:+.3f} {ci(st['ci95'])}, p {pf(st['p'])}. The temporal block is worth {abs(st['dMAE']):.2f}; a checkpoint-rule statement cannot be called the largest effect in the project.", "")
    J["identity_minus_syncfixed_single_rate_best"] = float(-st["dMAE"])

    # ---- H TEST
    D.p("## 8. TEST (first look, 2026-10-31; quoted as published, not re-evaluated)", "",
        "| Model | Parameters | Input | Loss | Schedule | Checkpoint rule | Seeds | n | TEST MAE |", "|---|---|---|---|---|---|---|---|---|",
        f"| sync, fixed clock | {SR['sync_fixed'][2]:,} | single-rate | MSE | 40-epoch cosine | best epoch on VAL | 3 | 1,277 | 4.043 |",
        f"| untuned bidirectional Mamba | {SR['mamba_tuned'][2]:,} | single-rate | MSE | 40-epoch cosine | best epoch on VAL | 3 | 1,277 | 4.020 |",
        f"| untuned BiGRU | {SR['bigru_tuned'][2]:,} | single-rate | MSE | 40-epoch cosine | best epoch on VAL | 3 | 1,277 | 4.105 |", "",
        "**Sentence for the slide:** the 2026-10-31 test look covered the single-rate models only and compared them with untuned BiGRU and Mamba baselines; there is no second look. "
        "An untuned baseline is a weaker reference than \"test set\" implies, so the two facts stay in one sentence.", "",
        "Published comparisons (README.md): sync − BiGRU −0.062, p = 0.093 (not significant); Mamba vs BiGRU p = 0.032. Uncorrected. The tuned baselines were found on 2026-11-10 and never evaluated on TEST; "
        "the multi-rate 2.29M model has never been evaluated on TEST.", "")

    # ---- claims
    D.p("## 9. Claims: defend / do not defend", "")
    b20, m20 = out5[("R20-last", "bigru")], out5[("R20-last", "mamba")]
    c9 = out5[("CYC-snap", "mamba")]
    R20p, R40p = cm["rules"]["R20-last"]["pairs"], cm["rules"]["R40-last"]["pairs"]
    mm20, mm40 = R20p["sync - bigru 5L (matched)"], R40p["sync - bigru 5L (matched)"]
    ma20 = R20p["sync - mamba 3L (matched)"]
    lb, lm = R20p["BiGRU layers: 5L - 3L"], R20p["Mamba layers: 3L - 2L"]
    ens5 = r20["ensembles"]["5"]
    hr = eq["A_best"]["pairs"]["sync_fixed - sync_hr"]
    slast = eq["A_last"]["pairs"]["sync_fixed - mamba_tuned"]
    tfb = eq["A_best"]["pairs"]["sync_fixed - panecho_tf"]
    swlo, swhi = min(ssw.values()), max(ssw.values())
    ens_b, ens_m = ens5["sync_vs_bigru"], ens5["sync_vs_mamba"]
    bestm = {r: mae[(best_by_rule[r], r)].mean() for r in R}
    tf_ok = False
    if tf2:
        x = J["sync_fixed_minus_tf_last_paired"]
        tf_ok = x["dMAE"] < 0 and x["ci95"][1] < 0
        tf_txt = f"{ns('sync_fixed')} − {ns('panecho_tf')}, single-rate, MSE, 40-epoch cosine, both at end of schedule, seeds 0–2, n = {n}: {x['dMAE']:+.3f} {ci(x['ci95'])}, p {pf(x['p'])} (uncorrected)"
    left = [
        f"**Lead.** The sync − BiGRU gap moves by {gap_shift['dMAE']:+.3f} {ci(gap_shift['ci95'])} when the same nine 40-epoch runs (3 models × 3 seeds) are read at the end of schedule (R40-last) instead of at the VAL-picked best epoch (R40-best); multi-rate, Huber, {nm('sync')} vs {nm('bigru')}, seeds 0–2, n = {n}.",
        f"Checkpoint-rule sensitivity differs by model and by setting. Multi-rate swings (end − best epoch, seeds 0–2): {nm('sync')} {sg(sw['sync']['dMAE'])}, {nm('mamba')} {sg(sw['mamba']['dMAE'])}, {nm('bigru')} {sg(sw['bigru']['dMAE'])}. Single-rate swings (1.14M–14.19M params, MSE): {swlo:+.3f} to {swhi:+.3f}, BiGRU included.",
        f"R20-last, 5 seeds, multi-rate, Huber: {nm('sync')} − {nm('mamba')} is {m20['dMAE']:+.3f}, 90% CI {ci(m20['ci90'])}, inside the pre-set ±0.10, so equivalent by TOST. On seeds 0–2 it passes at R40-best, R20-last, CYC-snap and CYC-last and fails at R40-last (section 4). At CYC-snap, 5 seeds, TOST passes while sync is {c9['dMAE']:+.3f} (p {pf(c9['p'])}); both the R20-last and the CYC-snap comparisons here are with the 2-layer 1.73M Mamba, which is not matched in size.",
        f"R20-last, seeds 0–2: {nm('sync')} − {nm('mamba3')} (matched size) is {ma20['dMAE']:+.3f}, 90% CI {ci(ma20['ci90'])}, also equivalent. The matched-size equivalence was tested only at R20-last (passes) and R40-last ({R40p['sync - mamba 3L (matched)']['dMAE']:+.3f}, 90% CI {ci(R40p['sync - mamba 3L (matched)']['ci90'])}, fails).",
        f"R20-last, 5 seeds: {nm('sync')} − {nm('bigru')} is {b20['dMAE']:+.3f} {ci(b20['ci95'])}, p {pf(b20['p'])} (uncorrected): ahead by point estimate, not significant (the data allow up to {abs(b20['ci95'][0]):.2f} better or {b20['ci95'][1]:.2f} worse).",
        f"Adding layers to the baselines to match sync's size changed neither at R20-last (seeds 0–2): matched BiGRU − tuned BiGRU {lb['dMAE']:+.3f} (p {pf(lb['p'])}), matched Mamba − tuned Mamba {lm['dMAE']:+.3f} (p {pf(lm['p'])}).",
        f"**Best single model always carries its rule** (an instance of the finding). Mamba ({M['mamba'][2]:,} params) is lowest under R20-last ({mae5[('mamba', 'R20-last')].mean():.3f}, 5 seeds{f"; {T10[ALL10]['MAE_mean']['mamba']:.3f}, {T10['K']} seeds" if T10 else ""}) and under both cyclic rules (CYC-snap {mae5[('mamba', 'CYC-snap')].mean():.3f}, 5 seeds; CYC-last {bestm['CYC-last']:.3f}, seeds 0–2); sync ({M['sync'][2]:,}) is lowest under R40-best ({bestm['R40-best']:.3f}, seeds 0–2) and BiGRU ({M['bigru'][2]:,}) under R40-last ({bestm['R40-last']:.3f}, seeds 0–2). These are point estimates (margins and intervals in section 1). Mamba's 5-member ensemble ({ens5['MAE']['mamba']:.3f}, R20-last) is the lowest of the three.",
        f"5-member ensembles at R20-last (seeds 0–4, K = 5): sync − BiGRU {ens_b['dMAE']:+.3f} {ci(ens_b['ci95'])} (p {pf(ens_b['p'])}) and sync − Mamba {ens_m['dMAE']:+.3f} {ci(ens_m['ci95'])} (p {pf(ens_m['p'])}). Quote both together; uncorrected; the arm was chosen after seeing seeds 0–2.",
        "TEST (first look only, 2026-10-31, single-rate models, best epoch on VAL, untuned baselines, n = 1,277): sync − BiGRU −0.062, p 0.093, as published.",
    ]
    right = [
        f"**sync beats BiGRU.** 5-seed interval at R20-last: {b20['dMAE']:+.3f} {ci(b20['ci95'])}, p {pf(b20['p'])}; it crosses 0. The 3-seed significant figure ({gap['R20-last']['dMAE']:+.3f}, p {pf(gap['R20-last']['p'])}) is not to be quoted alone: fresh seeds 3–4 give {fr['bigru']['dMAE']:+.3f} (p {pf(fr['bigru']['p'])}). Against the matched 5-layer BiGRU, {mm20['dMAE']:+.3f} (p {pf(mm20['p'])}, 3 seeds, R20-last) reverses to {mm40['dMAE']:+.3f} (p {pf(mm40['p'])}) at R40-last.",
        f"\"State-space models decay late and the GRU does not.\" Only true for the multi-rate 40-epoch Huber runs; in the single-rate runs every model is worse at its end than at its best epoch, the BiGRU by {ssw['bigru_tuned']:+.3f} and PanEcho's Transformer by {ssw['panecho_tf']:+.3f}.",
        f"\"The R40-last equivalence failure is predicted by the finding.\" The sync − Mamba gap moves by {ds['dMAE']:+.3f} because sync decays {ds['dMAE']:+.3f} more than the tuned 2-layer Mamba (p {pf(ds['p'])}): one fact stated twice, not corroboration.",
        f"\"Equivalent to Mamba\" without naming the rule. It fails at R40-last (multi-rate, tuned and matched Mamba) and fails for the single-rate model at the end of schedule ({slast['dMAE']:+.3f}, 90% CI {ci(slast['ci90'])}).",
        f"\"sync beats PanEcho's Transformer by {abs(tfb['dMAE']):.3f}\" as an end-of-schedule result: that is best epoch vs best epoch (single-rate, {SR['sync_fixed'][2]:,} vs {SR['panecho_tf'][2]:,} params). Our end of schedule against its best epoch is {st_mix['dMAE']:+.3f} {ci(st_mix['ci95'])}, p {pf(st_mix['p'])}.",
        f"\"Fewer parameters and FLOPs than the tuned Mamba\": the single-rate sync has {rm[0]:.3f}× the parameters and {rm[1]:.3f}× the FLOPs.",
        f"\"The checkpoint rule is the largest effect in the project\" (removing the temporal block is {abs(st['dMAE']):.2f}), and any statement about the size of architecture differences in other papers (none were measured).",
        "Any TEST claim about the multi-rate 2.29M model (never evaluated on TEST), or a second look.",
        f"\"The heart-rate clock helps\" (fixed clock − HR clock {hr['dMAE']:+.3f} {ci(hr['ci95'])} at best epoch, single-rate, {SR['sync_fixed'][2]:,} params; the final model uses a fixed learned period).",
    ]
    if T10:
        base10 = (f"R20-last, multi-rate, Huber, {nm('sync')} − {nm('bigru')}, {K10} seeds ({lab10}), n = {n}: {a10b['dMAE']:+.3f} {ci(a10b['ci95'])}, sync lower in {a10b['n_seeds_sync_lower']} of {K10} seeds, p {pf(a10b['p'])} uncorrected, "
                  f"{pf(a10b['p_x3_looks']) if a10b['p_x3_looks'] < 1 else '1'} after multiplying by the three looks (3, 5, 10 seeds). 5 seeds: {b20['dMAE']:+.3f} {ci(b20['ci95'])}, p {pf(b20['p'])}. "
                  f"Seeds 5–9 alone: {n10b['dMAE']:+.3f} {ci(n10b['ci95'])}, p {pf(n10b['p'])}.")
        wb = T10["wording_branch"]
        if wb.startswith("B1"):
            left.append(f"**10 seeds, ahead of tuned BiGRU at R20-last** (pre-decided wording, A14). {base10} The tuned BiGRU is the smaller model (1.74M vs 2.29M).")
        elif wb.startswith("B3"):
            right.append(f"**\"sync is ahead of BiGRU\" at 10 seeds:** no reliable advantage (pre-decided wording, A14). {base10}")
        else:
            left.append(f"**10 seeds beside 5** (pre-decided wording, A14: {'ahead by point estimate, not significant after the look correction' if 'nominal' in wb else 'ahead by point estimate, not significant'}). {base10}")
        left.append(f"Equivalence to tuned Mamba at R20-last, {K10} seeds (90% CI {ci(a10m['ci90'])}, sync − Mamba {a10m['dMAE']:+.3f}): TOST ±0.10 {'passes' if a10m['tost_0.10'] else 'FAILS'}; 2-layer 1.73M Mamba, not matched in size."
                    if a10m["tost_0.10"] else f"(Moved: see the right column.) sync − Mamba at {K10} seeds is {a10m['dMAE']:+.3f}.")
        if not a10m["tost_0.10"]:
            right.append(f"\"Equivalent to tuned Mamba at R20-last\" at {K10} seeds: 90% CI {ci(a10m['ci90'])}, TOST ±0.10 FAILS (it passed at 5 seeds).")
    if matched5:
        x5b, x5m = res5["bigru5"], res5["mamba3"]
        left.append(f"Matched baselines at R20-last with 5 seeds (declared extension, A11; reported beside the pre-registered 3-seed result, not the headline): {nm('sync')} − {nm('bigru5')} {x5b['dMAE']:+.3f} {ci(x5b['ci95'])}, p {pf(x5b['p'])} uncorrected, {pf(min(1.0, 2 * x5b['p']))} after multiplying by the two looks (3 and 5 seeds); {nm('sync')} − {nm('mamba3')} {x5m['dMAE']:+.3f} {ci(x5m['ci95'])}, p {pf(x5m['p'])}, 90% CI {ci(x5m['ci90'])}, TOST ±0.10 {'passes' if x5m['tost'] else 'FAILS'}.")
    if tf2 and tf_ok:
        left.append(f"**Efficiency, supported under end-of-schedule weights.** {tf_txt}. {rp:.1f}× fewer parameters and {rf:.1f}× fewer FLOPs than the Transformer (heads only).")
    elif tf2:
        right.append(f"**Efficiency claim against PanEcho's Transformer.** {tf_txt}: the 95% CI does not lie below 0, so it is not established at the end of schedule; state the {rp:.1f}×/{rf:.1f}× size difference without a win (footnote; rule A13). The tuned Mamba ({SR['mamba_tuned'][2]:,} params) is the small model that does beat that Transformer at the end of schedule: "
                     f"{J['mamba_tuned_minus_tf_last']['dMAE']:+.3f} {ci(J['mamba_tuned_minus_tf_last']['ci95'])}, p {pf(J['mamba_tuned_minus_tf_last']['p'])} (uncorrected, same labels); say so if the size comparison is shown.")
    else:
        right.append(f"**Efficiency claim against PanEcho's Transformer** (single-rate, {SR['sync_fixed'][2]:,} vs {SR['panecho_tf'][2]:,} params): the third Transformer seed has not landed, so there is no paired end-of-schedule result. Footnote only, naming the rule: best epoch vs best epoch {tfb['dMAE']:+.3f} {ci(tfb['ci95'])}, seeds 0–2. A 2-seed result is not quoted.")
    D.p("| We can defend | We cannot defend |", "|---|---|")
    for i in range(max(len(left), len(right))):
        D.p(f"| {left[i] if i < len(left) else ''} | {right[i] if i < len(right) else ''} |")
    D.p("", "Decision rule for the efficiency column (fixed before the third Transformer seed was read, 2026-11-26): defend it only if the paired end-of-schedule 95% CI lies entirely below 0; otherwise it goes in the second column with its interval.", "")

    # ---- disagreements
    D.p("## 10. Corrections applied (accepted by the user, 2026-11-26; the results win)", "",
        f"1. **Fresh seeds:** the earlier figure −0.033 (Entry 4, A12) is −0.032: the saved value is {fr['bigru']['dMAE']:+.4f}.",
        "2. **\"Mamba is the best single model\"** always carries its rule: R20-last and both cyclic rules; sync under R40-best; BiGRU under R40-last (section 1).",
        f"3. **The 0.23 comparison** is with our own sync − BiGRU gaps only ({min(abs(v) for v in gaps.values()):.3f}–{max(abs(v) for v in gaps.values()):.3f}; ratio {ratio[0]:.1f}–{ratio[-1]:.1f}). No statement about any paper's numbers. \"Architecture gaps\" without the sync − BiGRU qualifier is too broad: the sync − Mamba gaps at single rules are 0.006–0.072 (section 4).",
        "4. **The R40-last equivalence failure as a restatement of the decay difference** is shown for the tuned 2-layer Mamba only; the matched 3-layer Mamba was trained without per-epoch validation, so it has no best-epoch evaluation.",
        "5. **Matched-size equivalence** was tested at R20-last and R40-last only; the CYC-snap comparison used the 2-layer 1.73M Mamba (table in section 5).",
        "6. **TEST first look:** single-rate only, against untuned baselines, in one sentence (section 8).", "")
    # ---- limitations
    D.p("## 11. Limitations (write these on the slides)", "",
        f"1. **The arm was chosen after the fact.** R20-last was chosen as the primary arm after seeing seeds 0–2 of all five arms. Two fresh seeds shrank the gap from −0.084 (seeds 0–2) to {b20['dMAE']:+.3f} (seeds 0–4), and the fresh seeds alone give {fr['bigru']['dMAE']:+.3f} {ci(fr['bigru']['ci95'])}, p {pf(fr['bigru']['p'])}."
        + (f" The extension to {K10} seeds was decided after the 5-seed result (p 0.102) had been read: the {K10}-seed gap is {a10b['dMAE']:+.3f} {ci(a10b['ci95'])}, p {pf(a10b['p'])} "
           f"({pf(a10b['p_x3_looks']) if a10b['p_x3_looks'] < 1 else '1'} after the three looks), and seeds 5–9 alone give {n10b['dMAE']:+.3f} {ci(n10b['ci95'])}, p {pf(n10b['p'])}." if T10 else ""),
        "2. **The R40-last equivalence failure is a restatement of the decay difference, not independent support.** Equivalence was tested at matched size (3-layer Mamba, 2,167,041 params) under two rules: it passes at R20-last and fails at R40-last. The restatement is shown only for the tuned 2-layer Mamba (the gap change of +0.083 equals the swing difference); the matched 3-layer Mamba has no best-epoch evaluation, so the same check cannot be made for it.",
        "3. **TEST.** The 2026-10-31 test look covered the single-rate models only and compared them with untuned BiGRU and Mamba baselines (best epoch on VAL); there is no second look.",
        f"4. **Mamba is the best single model and the best ensemble at R20-last** ({mae5[('mamba', 'R20-last')].mean():.3f}; ensemble of 5: {r20['ensembles']['5']['MAE']['mamba']:.3f}"
        + (f"; {T10['K']} seeds {T10[ALL10]['MAE_mean']['mamba']:.3f}, ensemble of {T10['K']}: {T10['ensembles'][str(T10['K'])]['MAE']['mamba']:.3f}" if T10 else "") + "); under other rules the order changes (section 1).",
        "5. **The best epoch is picked on VAL,** so R40-best is optimistic for every model, and the swing contains that optimism as well as late degradation.",
        "6. **The intervals resample videos, not seeds;** 3, 5 or 10 seeds per model as labelled, and the two seeds added after the first three showed how much a 3-seed gap can move."
        + (f" The {'video sample is the larger source of uncertainty' if a10b['se'] > a10b['seed_se'] else 'seeds are the larger source of uncertainty'} (sync − BiGRU, {K10} seeds: standard error {a10b['se']:.3f} from videos, {a10b['seed_se']:.3f} from seeds), and all {n} videos are one validation set from one centre; seeds 5–9 are new seeds, not new videos." if T10 else ""),
        "7. **Multiplicity.** The p values are uncorrected except where the table says Holm; five checkpoint rules and several baselines were examined.",
        "8. **Frozen encoder.** Results depend on the frozen PanEcho image encoder (CC BY-NC-SA weights, not retrained here); the temporal block is trained on cached features.",
        "9. **Data.** EchoNet-Dynamic (Stanford AIMI, https://doi.org/10.71718/yqp5-y078); aggregates only, no per-video predictions are shown.", "")

    # ---- open decisions
    D.p("## 12. Open decisions for the user before the talk", "")
    op = ["1. **The public README** (GitHub) still says \"Validation: sync beats BiGRU by 0.093 MAE (p = 0.011)\". That is best-epoch, single-rate, against an untuned BiGRU, and the talk does not defend it. Correcting it needs a push, which has not been made. Decide whether to fix it before the talk or say on the slide that the README predates this analysis.",
          "2. **Uncorrected p values.** The tables show uncorrected p values and Holm only where stated. Decide whether the slide shows the interval only (recommended) or the p value too.",
          ("3. **How to present the capacity-matched gap** next to the tuned gap: " + (
              f"at 5 seeds, R20-last, sync − matched BiGRU is {res5['bigru5']['dMAE']:+.3f} {ci(res5['bigru5']['ci95'])}, p {pf(res5['bigru5']['p'])} and sync − tuned BiGRU is {b20['dMAE']:+.3f} {ci(b20['ci95'])}, p {pf(b20['p'])}. "
              f"The matched row is nominally below 0.05 (uncorrected, declared extension; {pf(min(1.0, 2 * res5['bigru5']['p']))} after multiplying by the two looks; 3 seeds {mm20['dMAE']:+.3f}, p {pf(mm20['p'])}) and reverses at R40-last ({mm40['dMAE']:+.3f}, p {pf(mm40['p'])}). "
              if matched5 else "the matched 3-seed gap (−0.098, p 0.032) next to the 5-seed tuned gap (−0.063, p 0.10). ")
           + "The rule F choice is B2 for the wording, matched result beside it (A12: whatever the 5-seed matched numbers are). Confirm, because the two point estimates invite the question."),
          "4. **The code changes for the cross-validation work** (dataset folds, training flags, tests) are uncommitted and unused in this deliverable. Commit, or leave."]
    if tf2:
        x = J["sync_fixed_minus_tf_last_paired"]
        op.append(f"5. **Efficiency row:** the third Transformer seed landed. Paired end-of-schedule result {x['dMAE']:+.3f} {ci(x['ci95'])}, p {pf(x['p'])}; by the pre-registered rule (A13) it is {'defended' if tf_ok else 'a footnote, not a headline'}. No further decision unless you want it off the slides.")
    else:
        op.append("5. **Efficiency row:** the third Transformer seed has not landed, so the PanEcho comparison is a footnote with the best-epoch rule named (rule A13).")
    if matched5:
        op.append("6. **The 5-seed matched rows** are a declared extension; the outline shows them beside the pre-registered 3-seed rows (slides on Mamba and on size). Say if you want them in the backup only.")
    if T10:
        op.append(f"{len(op) + 1}. **10-seed wording.** Pre-decided branch: {T10['wording_branch']}. The standing rule \"no slide says sync is significantly ahead of BiGRU\" (B2) was set for the 5-seed result; decide whether the {K10}-seed line goes on the BiGRU slide or only in the backup.")
        if T10["missing_runs"]:
            op.append(f"{len(op) + 1}. **Missing runs** in the 10-seed extension: {', '.join(T10['missing_runs'])} (failed twice). The analysis uses K = {K10}.")
    D.p(*op, "")

    # ---- figures
    ink, ink2 = "#0b0b0b", "#52514e"
    col = {"sync": "#2a78d6", "bigru": "#eb6834", "mamba": "#1baf7a", "sync_fixed": "#2a78d6", "sync_hr": "#86b6ef", "bigru_tuned": "#eb6834", "mamba_tuned": "#1baf7a", "panecho_tf": "#6b6a66"}
    plt.rcParams.update({"font.family": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 11, "axes.edgecolor": "#d9d8d4", "axes.linewidth": 1.0,
                         "xtick.color": ink2, "ytick.color": ink2, "axes.labelcolor": ink2, "text.color": ink, "savefig.dpi": 200})

    def clean(ax):
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color="#e6e5e1", lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)

    # Fig 1
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 5.2), sharey=True, gridspec_kw={"width_ratios": [3, 5]})
    def slope(ax, xs, b, l, c, label, size, swing):
        for k in range(len(b)):
            ax.plot([xs[0], xs[1]], [b[k], l[k]], color=c, lw=1.4, alpha=0.55, zorder=2, solid_capstyle="round")
            ax.scatter([xs[0]], [b[k]], s=46, color="white", edgecolor=c, lw=1.6, zorder=3)
            ax.scatter([xs[1]], [l[k]], s=46, color=c, edgecolor="white", lw=1.2, zorder=3)
        ax.plot([xs[0], xs[1]], [np.mean(b), np.mean(l)], color=c, lw=3, zorder=4)
        ax.text((xs[0] + xs[1]) / 2, max(max(b), max(l)) + 0.022, sg(swing), ha="center", va="bottom", color=ink, fontsize=11, weight="bold")
    ax = axs[0]
    for i, m in enumerate(("sync", "bigru", "mamba")):
        b = mae[(m, "R40-best")]
        l = mae[(m, "R40-last")]
        slope(ax, (i - 0.18, i + 0.18), list(b), list(l), col[m], nm(m), 46, sw[m]["dMAE"])
    ax.set_xticks(range(3), [f"{l}\n{M[k][2] / 1e6:.2f}M params" for k, l in (("sync", "sync"), ("bigru", "tuned BiGRU"), ("mamba", "tuned Mamba"))])
    ax.set_title("Multi-rate (2.29M / 1.74M / 1.73M), Huber", loc="left", fontsize=11.5, color=ink, pad=26)
    ax.set_ylabel("Validation MAE (EF points)")
    ax = axs[1]
    for i, m in enumerate(SR):
        b = [x.mean() for x in e_single(m, "best")]
        if m == "panecho_tf":
            if tf2:
                l = [x.mean() for x in e_single(m, "last")]
            else:
                l = [json.load(open(R_DIR / f"{SR[m][0]}_s{s}" / "eval_VAL.json"))["log"][-1]["val_MAE"] for s in S3]
        else:
            l = [x.mean() for x in e_single(m, "last")]
        slope(ax, (i - 0.18, i + 0.18), b, l, col[m], ns(m), 46, float(np.mean(l) - np.mean(b)))
    ax.set_xticks(range(5), [f"{k}\n{SR[m][2] / 1e6:.2f}M" for m, k in (("sync_fixed", "sync fixed"), ("sync_hr", "sync HR"), ("mamba_tuned", "tuned\nMamba"),
                                                                       ("bigru_tuned", "tuned\nBiGRU"), ("panecho_tf", "PanEcho\nTransformer"))])
    ax.set_title("Single-rate counter-example, MSE", loc="left", fontsize=11.5, color=ink, pad=26)
    for a in axs:
        clean(a)
        a.set_ylim(3.75, 4.50)
        a.tick_params(labelbottom=True)
    axs[0].text(0.0, 1.015, "nine runs: 3 models × 3 seeds", transform=axs[0].transAxes, fontsize=9.5, color=ink2)
    fig.text(0.01, 0.985, "The same runs, read at two checkpoints: open = best epoch picked on VAL, filled = end of the 40-epoch schedule", fontsize=13, color=ink, weight="bold", va="top")
    axs[1].text(0.0, 1.015, "fifteen runs: 5 models × 3 seeds; smaller models, single-rate features", transform=axs[1].transAxes, fontsize=9.5, color=ink2)
    fig.text(0.01, 0.005, f"VAL, n = {n}, 4 clips. One line per seed (0–2), thick line = mean. Number above each group: mean change, end of schedule − best epoch. "
             + ("PanEcho Transformer: retrained runs." if tf2 else "PanEcho Transformer: end values from the per-epoch log."), fontsize=8.5, color=ink2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(FIG / "fig1_checkpoint_rule_swing.png", facecolor="white")
    plt.close(fig)

    # Fig 2
    fig, ax = plt.subplots(figsize=(8.8 if matched5 else 7.2, 4.8))
    order = [("sync", "sync\n2.29M"), ("bigru", "tuned BiGRU\n1.74M"), ("mamba", "tuned Mamba\n1.73M")]
    if matched5:
        order += [("bigru5", "matched BiGRU\n2.34M"), ("mamba3", "matched Mamba\n2.17M")]
    cc = {"sync": "#2a78d6", "bigru": "#eb6834", "mamba": "#1baf7a", "bigru5": "#eb6834", "mamba3": "#1baf7a"}
    for i, (m, lab) in enumerate(order):
        v = np.array([x.mean() for x in e_multi(m, "R20-last", S5)])
        xs = i + np.linspace(-0.14, 0.14, len(v))
        ax.scatter(xs, v, s=64, color=cc[m] if m in ("sync", "bigru", "mamba") else "white", edgecolor=cc[m], lw=1.6, zorder=3)
        ax.plot([i - 0.26, i + 0.26], [v.mean(), v.mean()], color=ink, lw=2, zorder=4)
        ax.text(i + 0.29, v.mean(), f"{v.mean():.3f}", va="center", ha="left", color=ink, fontsize=11, weight="bold")
    ax.set_xticks(range(len(order)), [l for _, l in order])
    ax.set_xlim(-0.5, len(order) - 0.2)
    clean(ax)
    ax.set_ylabel("Validation MAE (EF points)")
    ax.set_title("R20-last, multi-rate, Huber: 5 seeds per model", loc="left", fontsize=12, color=ink)
    fig.text(0.01, 0.01, mt(f"VAL, n = {n}. Dots = seeds 0–4 (left to right), black line = mean. 20-epoch cosine, end-of-schedule EMA weights.\n"
             f"sync − tuned BiGRU {b20['dMAE']:+.3f} {ci(b20['ci95'])}, p {b20['p']:.2f}; sync − tuned Mamba {m20['dMAE']:+.3f} {ci(m20['ci95'])}, p {m20['p']:.2f} (uncorrected)."),
             fontsize=8.5, color=ink2)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(FIG / "fig2_r20_last_5seeds.png", facecolor="white")
    plt.close(fig)

    # Fig 4, only with the 10-seed extension
    f4 = FIG / "fig4_r20_last_10seeds.png"
    if T10:
        fig, ax = plt.subplots(figsize=(7.6, 4.9))
        q = T10[ALL10]
        for i, (m, lab) in enumerate((("sync", "sync\n2.29M"), ("bigru", "tuned BiGRU\n1.74M"), ("mamba", "tuned Mamba\n1.73M"))):
            v = np.array(q["MAE_per_seed"][m])
            xs = i + np.linspace(-0.24, 0.24, len(v))
            old = np.array([s < 5 for s in q["seeds"]])
            ax.scatter(xs[old], v[old], s=58, color=cc[m], edgecolor="white", lw=1.2, zorder=3)
            ax.scatter(xs[~old], v[~old], s=58, color="white", edgecolor=cc[m], lw=1.7, zorder=3)
            ax.plot([i - 0.32, i + 0.32], [v.mean(), v.mean()], color=ink, lw=2, zorder=4)
            ax.text(i + 0.35, v.mean(), f"{v.mean():.3f}", va="center", ha="left", color=ink, fontsize=11, weight="bold")
        ax.set_xticks(range(3), ["sync\n2.29M", "tuned BiGRU\n1.74M", "tuned Mamba\n1.73M"])
        ax.set_xlim(-0.5, 2.75)
        clean(ax)
        ax.set_ylabel("Validation MAE (EF points)")
        ax.set_title(f"R20-last, multi-rate, Huber: {K10} seeds per model", loc="left", fontsize=12, color=ink)
        fig.text(0.01, 0.01, mt(f"VAL, n = {n}. Filled = seeds 0–4 (already reported), open = seeds 5–9, line = mean of all. 20-epoch cosine, end-of-schedule EMA weights.\n"
                 f"sync − tuned BiGRU {a10b['dMAE']:+.3f} {ci(a10b['ci95'])}, p {a10b['p']:.3f}; sync − tuned Mamba {a10m['dMAE']:+.3f} {ci(a10m['ci95'])}, p {a10m['p']:.3f} (uncorrected)."),
                 fontsize=8.5, color=ink2)
        fig.tight_layout(rect=(0, 0.09, 1, 1))
        fig.savefig(f4, facecolor="white")
        plt.close(fig)

    # Fig 3, only with the third Transformer seed
    f3 = FIG / "fig3_efficiency.png"
    if tf2:
        fig, axs = plt.subplots(1, 2, figsize=(11.8, 5.2), sharey=True)
        for ax, key, xl, ticks, lim in ((axs[0], "params", "Parameters (heads only, log scale)", {1e6: "1M", 2e6: "2M", 5e6: "5M", 1e7: "10M", 2e7: "20M"}, (0.9e6, 2.2e7)),
                                        (axs[1], "gflops", "GFLOP per clip (heads only, T = 32, log scale)", {0.05: "0.05", 0.1: "0.1", 0.2: "0.2", 0.5: "0.5", 1.0: "1.0"}, (0.05, 1.4))):
            for m, lab in (("sync_fixed", "sync fixed"), ("mamba_tuned", "tuned Mamba"), ("bigru_tuned", "tuned BiGRU"), ("panecho_tf", "PanEcho Transformer")):
                bk = {"mamba_tuned": "mamba", "bigru_tuned": "bigru"}.get(m, m)
                x = bench[bk][key]
                lo = np.mean([z.mean() for z in e_single(m, "last")])
                be = np.mean([z.mean() for z in e_single(m, "best")])
                ax.plot([x, x], [be, lo], color="#d9d8d4", lw=1.2, zorder=1)
                ax.scatter([x], [lo], s=70, color=col[m], zorder=3, edgecolor="white", lw=1.2)
                ax.scatter([x], [be], s=70, color="white", edgecolor=col[m], lw=1.6, zorder=3)
                right = m != "panecho_tf"
                size = f"{bench[bk]['params'] / 1e6:.2f}M" if key == "params" else f"{bench[bk]['gflops']:.3f}"
                ax.annotate(f"{lab}, {size}", (x, lo), textcoords="offset points", xytext=(11 if right else -11, 0), ha="left" if right else "right", va="center", fontsize=9.5, color=ink2,
                            bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
            ax.set_xscale("log")
            ax.set_xlim(*lim)
            ax.xaxis.set_major_locator(plt.FixedLocator(list(ticks)))
            ax.xaxis.set_major_formatter(plt.FixedFormatter(list(ticks.values())))
            ax.xaxis.set_minor_locator(plt.NullLocator())
            ax.set_xlabel(xl)
            clean(ax)
        axs[0].set_ylabel("Validation MAE (EF points)")
        x3 = J["sync_fixed_minus_tf_last_paired"]
        fig.text(0.01, 0.985, "12× fewer parameters than PanEcho's Transformer; lower error at the end of schedule is " + ("established" if tf_ok else "not established"), fontsize=12.5, color=ink, weight="bold", va="top")
        axs[0].set_title("filled = end of schedule, open = best epoch picked on VAL", loc="left", fontsize=10.5, color=ink2, pad=8)
        fig.text(0.01, 0.01, mt(f"VAL, n = {n}, 4 clips, single-rate, MSE, 40-epoch cosine, mean of seeds 0–2 (Transformer: retrained runs). Frozen encoder excluded from both axes.\n"
                 f"sync fixed − PanEcho Transformer: end of schedule {x3['dMAE']:+.3f} {ci(x3['ci95'])}, p {x3['p']:.2f}; best epoch {tfb['dMAE']:+.3f} {ci(tfb['ci95'])} (uncorrected)."), fontsize=8.5, color=ink2)
        fig.tight_layout(rect=(0, 0.075, 1, 0.955))
        fig.savefig(f3, facecolor="white")
        plt.close(fig)
    else:
        if f3.exists():
            f3.unlink()
        D.p("*Figure 3 (parameters and FLOPs against MAE) is not made: the third Transformer seed has not landed.*", "")
    D.p("", "Every figure: VAL only, aggregates only. Tables above hold the same numbers.")

    J["panecho_tf_efficiency_defended"] = bool(tf2 and tf_ok)
    text = re.sub(r"(?<![\w.])-(?=\d)", "−", "\n".join(D.out) + "\n")       # minus sign for negative numbers only
    (R_DIR / "talk_numbers.md").write_text(text, encoding="utf-8")
    (R_DIR / "talk_numbers.json").write_text(json.dumps(J, indent=1, default=float), encoding="utf-8")
    print("wrote", R_DIR / "talk_numbers.md", "and", FIG)
    print("Transformer third seed:", tf2, "| matched 5 seeds:", matched5, "| 10 seeds:", T10["K"] if T10 else False)


if __name__ == "__main__":
    main()
