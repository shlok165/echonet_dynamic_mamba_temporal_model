r"""Two-page comparison report (A4) of the multi-rate sync model, laid out like the earlier baseline reports.

Columns: sync on the multi-rate input (new), sync on the 3-frame stack only (previous), and the tuned BiGRU
on the same multi-rate input. Validation set, mean of 3 seeds, 4 clips per video. Every number is read from
results/<run>/ (eval_VAL.json, val_preds_T32.npz) or the training logs; nothing is typed in. No test-set evaluation.

Usage: py.cmd scripts\build_multirate_report.py [--out C:\Users\SHLOK\Desktop\AI\project\Multirate_Sync_Report.pdf]
"""
import argparse
import json
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from cardiac import config  # noqa: E402
from cardiac import metrics as M  # noqa: E402
from compare_vs_bigru import errors, paired  # noqa: E402

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
HEAD_NEW, HEAD_OTHER, HEAD_LABEL = "#D6EFD8", "#F4F4F2", "#F4F4F2"
LOGS = Path(r"E:\echo_project\logs")
TITLE = "Multi-Rate Sync Report — EF Prediction on EchoNet-Dynamic"
MR, EMA = "pe3xd24x1", "ema"
MODELS = [  # (column label, runs)
    ("Sync\nmulti-rate\n(new)",[f"{MR}_sync_novol_fixed_{EMA}_s{s}" for s in range(3)]),
    ("Sync\n3-frame stack\n(previous)",[f"pe3_sync_novol_fixed_{EMA}_s{s}" for s in range(3)]),
    ("BiGRU\ntuned\nmulti-rate",[f"{MR}_bigru_drop1_{EMA}_s{s}" for s in range(3)]),
]


def done(run):
    f = config.RESULTS / run / "eval_VAL.json"
    return f.exists() and "probe" in json.loads(f.read_text()) and (config.RESULTS / run / "val_preds_T32.npz").exists()


MODELS = [(lab, [x for x in runs if done(x)]) for lab, runs in MODELS]   # finished seeds only


def load(runs):
    return [json.loads((config.RESULTS / r / "eval_VAL.json").read_text()) for r in runs]


def ens_mae(runs):
    ps, y = [], None
    for r in runs:
        d = np.load(config.RESULTS / r / "val_preds_T32.npz", allow_pickle=True)
        u, p = M.video_mean(d["vid"], d["pred"])
        _, y = M.video_mean(d["vid"], d["ef"])
        ps.append(p)
    return float(np.abs(np.mean(ps, 0) - y).mean())


def epoch_seconds(run):
    """Median seconds per epoch (train + validation) from the training log; robust to an interrupted, resumed run."""
    t = []
    for line in (LOGS / f"train_{run}.log").read_text(encoding="utf-8-sig", errors="ignore").splitlines():
        if line.startswith('{"epoch"'):
            e = json.loads(line)
            t.append(e["train_time_s"] + e["val_time_s"])
    return float(np.median(t))


def collect():
    evs = [load(r) for _, r in MODELS]
    mean = lambda f: [float(np.mean([f(e) for e in ev])) for ev in evs]  # noqa: E731
    sd = lambda f: [float(np.std([f(e) for e in ev], ddof=1)) for ev in evs]  # noqa: E731
    ef = lambda k: (lambda e: e["by_T"]["32"]["ef"][k])  # noqa: E731
    r = {"mae": mean(ef("MAE")), "mae_sd": sd(ef("MAE")), "rmse": mean(ef("RMSE")), "r2": mean(ef("R2")),
         "pearson": mean(ef("Pearson")), "spearman": mean(ef("Spearman")), "within5": mean(ef("within5")),
         "auc50": mean(ef("AUROC_lt50")), "auc40": mean(ef("AUROC_lt40")),
         "bias": mean(lambda e: e["by_T"]["32"]["ef"]["bland_altman"]["bias"]),
         "loa": mean(lambda e: e["by_T"]["32"]["ef"]["bland_altman"]["loa_high"] -
                     e["by_T"]["32"]["ef"]["bland_altman"]["loa_low"]),
         "shuffle": mean(lambda e: e["by_T"]["32"]["shuffle_change"]["MAE"]),
         "ed": mean(lambda e: e["probe"]["32"]["Z"]["test"]["ED"]["mean"]),
         "es": mean(lambda e: e["probe"]["32"]["Z"]["test"]["ES"]["mean"]),
         "cos": mean(lambda e: e["by_T"]["32"]["cosine_smoothness"]),
         "acf": mean(lambda e: e["by_T"]["32"]["periodicity"]["autocorr_peak_mean"]),
         "clip_sd": mean(lambda e: e["by_T"]["32"]["ef_std_across_clips"]["mean_std"]),
         "ms": mean(lambda e: e["by_T"]["32"]["infer_model_ms_per_video"]),
         "params": [ev[0]["params_trainable"] if "params_trainable" in ev[0] else ev[0]["params_total"] for ev in evs],
         "sweep": {T: mean(lambda e, T=T: e["by_T"][T]["ef"]["MAE"]) for T in ("8", "16", "32", "64", "128")},
         "ens": [ens_mae(runs) for _, runs in MODELS],
         "train_min": [float(np.mean([epoch_seconds(x) for x in runs])) *
                       evs[i][0]["train_args"]["epochs"] / 60 for i, (_, runs) in enumerate(MODELS)],
         "epochs": evs[0][0]["train_args"]["epochs"], "lr": evs[0][0]["train_args"]["lr"],
         "n_val": evs[0][0]["by_T"]["32"]["ef"]["n"], "n_seeds": [len(runs) for _, runs in MODELS]}
    e0 = errors(MODELS[0][1], "val")[1]
    r["paired"] = [None] + [paired(e0, errors(runs, "val")[1]) for _, runs in MODELS[1:]]
    return r


def fmt_p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def table(ax, bbox, rows, cols, best=None, fs=8.6, label_w=0.36):
    """rows: [(label, [text per column])]; best: per-row index of the bold cell (or None)."""
    ax.axis("off")
    n = len(cols) - 1
    tb = ax.table(cellText=[r[1] for r in rows], rowLabels=None, colLabels=None, loc="center", cellLoc="center",
                  bbox=bbox, colWidths=[(1 - label_w) / n] * n)
    tb.auto_set_font_size(False)
    tb.set_fontsize(fs)
    # matplotlib row labels sit outside the bbox, so labels and headers are drawn as ordinary cells
    plt.setp(tb.get_celld().values(), visible=False)
    x0, y0, w, h = bbox
    rh = h / (len(rows) + 2.1)
    xs = [x0, x0 + w * label_w] + [x0 + w * (label_w + (1 - label_w) * (i + 1) / n) for i in range(n)]
    y = y0 + h

    def cell(i, yt, hh, text, face=None, bold=False, left=False, size=fs):
        ax.add_patch(plt.Rectangle((xs[i], yt - hh), xs[i + 1] - xs[i], hh, fc=face or "white", ec=GRID, lw=0.7,
                                   transform=ax.transAxes, clip_on=False))
        ax.text(xs[i] + 0.012 if left else (xs[i] + xs[i + 1]) / 2, yt - hh / 2, text, ha="left" if left else "center",
                va="center", fontsize=size, color=INK, fontweight="bold" if bold else "normal",
                transform=ax.transAxes, linespacing=1.25)

    cell(0, y, 2.1 * rh, cols[0], HEAD_LABEL, True, True)
    for i, c in enumerate(cols[1:]):
        cell(i + 1, y, 2.1 * rh, c, HEAD_NEW if i == 0 and len(cols) > 2 and "new" in c else HEAD_OTHER, True,
             size=fs - 0.4)
    y -= 2.1 * rh
    for k, (lab, vals) in enumerate(rows):
        cell(0, y, rh, lab, HEAD_LABEL, False, True)
        for i, v in enumerate(vals):
            cell(i + 1, y, rh, v, bold=best is not None and best[k] is not None and i in best[k])
        y -= rh


def best_of(vals, direction):
    if direction is None:
        return None
    a = np.abs(vals) if direction == "abs" else np.asarray(vals, float)
    t = a.max() if direction == "high" else a.min()
    return {i for i, v in enumerate(a) if np.isclose(v, t, rtol=0, atol=5e-4)}


def para(fig, y, text, width=94, fs=9.6, bold_lead=None, x=0.085, lh=0.0165):
    lines = textwrap.wrap((bold_lead + " " if bold_lead else "") + text, width)
    for i, line in enumerate(lines):
        if i == 0 and bold_lead:
            t = fig.text(x, y, bold_lead, fontsize=fs, color=INK, fontweight="bold", va="top")
            fig.canvas.draw()
            wpx = t.get_window_extent().width / fig.bbox.width
            fig.text(x + wpx * 1.1 + 0.006, y, line[len(bold_lead):].strip(), fontsize=fs, color=INK2, va="top")
        else:
            fig.text(x, y, line, fontsize=fs, color=INK2, va="top")
        y -= lh
    return y - 0.006


def footer(fig, page):
    fig.text(0.085, 0.035, TITLE, fontsize=7.5, color=MUTED)
    fig.text(0.915, 0.035, f"Page {page} of 2", fontsize=7.5, color=MUTED, ha="right")


def build(r, out):
    cols = ["Metric"] + [m[0] for m in MODELS]
    f3 = lambda v: [f"{x:.3f}" for x in v]  # noqa: E731
    f2 = lambda v: [f"{x:.2f}" for x in v]  # noqa: E731
    d_prev, d_gru = r["paired"][1], r["paired"][2]
    pair_txt = ["—"] + [f"{p[0]:+.3f} ({fmt_p(p[3])})".replace("-", "−") for p in r["paired"][1:]]
    with PdfPages(out) as pdf:
        # ---------------------------------------------------------------- page 1
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.085, 0.945, "Multi-Rate Sync Report — EF Prediction", fontsize=19, fontweight="bold", color=INK)
        fig.text(0.085, 0.918, "on EchoNet-Dynamic", fontsize=19, fontweight="bold", color=INK)
        lead = (f"The multi-rate sync model reaches a validation MAE of {r['mae'][0]:.3f} and R² of {r['r2'][0]:.3f}, "
                f"against {r['mae'][1]:.3f} for the previous sync model ({d_prev[0]:+.3f}, {fmt_p(d_prev[3])}). "
                f"On the same input the tuned BiGRU reaches {r['mae'][2]:.3f} ({d_gru[0]:+.3f}, {fmt_p(d_gru[3])}). "
                f"These are validation results; the test set was not used.")
        y = para(fig, 0.893, lead, width=92, fs=10.4, lh=0.0178)
        fig.text(0.085, y - 0.006, "Setup", fontsize=13.5, fontweight="bold", color=INK, va="top")
        y -= 0.036
        y = para(fig, y, "frozen PanEcho ConvNeXt-T per-frame encoder → fusion of the feature streams → temporal block "
                 "→ mean pooling over real frames → linear EF head. Only the temporal block and head are trained.",
                 bold_lead="Pipeline:")
        y = para(fig, y, "four feature streams per frame from the same frozen encoder, concatenated: 3-frame stacks "
                 "(t−1, t, t+1), (t−2, t, t+2) and (t−4, t, t+4) as the three input channels, plus the single frame. "
                 "The previous model used only the (t−1, t, t+1) stack.", bold_lead="Multi-rate input (new):")
        y = para(fig, y, "sync, 2 layers: bidirectional selective state-space layer with a rotating state (fixed "
                 f"clock). {r['params'][0] / 1e6:.2f}M trained parameters on the multi-rate input "
                 f"({r['params'][1] / 1e6:.2f}M previously; BiGRU {r['params'][2] / 1e6:.2f}M).", bold_lead="Temporal block:")
        y = para(fig, y, "tuned on validation, same input: BiGRU (3 layers, inter-layer dropout 0.1).",
                 bold_lead="Baseline:")
        y = para(fig, y, "EchoNet-Dynamic official split (7,465 / 1,288 / 1,277 videos); T = 32 frames, stride 2, "
                 f"loop padding; AdamW (lr {r['lr']:g}, cosine), batch 16, {r['epochs']} epochs, weight EMA 0.999, "
                 "seeds 0–2 (the table gives the number finished per model). Evaluation uses 4 evenly spaced clips per video.", bold_lead="Shared protocol:")
        y = para(fig, y, "No ED/ES supervision in the EF model; ED/ES is tested only with a frozen linear probe.")
        fig.text(0.085, y - 0.006, f"Results (validation set, T = 32, mean over seeds, n = {r['n_val']:,})",
                 fontsize=13.5, fontweight="bold", color=INK, va="top")
        rows = [
            ("Seeds finished", [str(x) for x in r["n_seeds"]], None),
            ("MAE ↓", f3(r["mae"]), best_of(r["mae"], "low")),
            ("MAE, SD over seeds", f3(r["mae_sd"]), None),
            ("MAE of the seed ensemble ↓", f3(r["ens"]), best_of(r["ens"], "low")),
            ("MAE difference, new sync − model", pair_txt, None),
            ("RMSE ↓", f3(r["rmse"]), best_of(r["rmse"], "low")),
            ("R² ↑", f3(r["r2"]), best_of(r["r2"], "high")),
            ("Pearson r / Spearman ρ ↑", [f"{a:.3f} / {b:.3f}" for a, b in zip(r["pearson"], r["spearman"])],
             best_of(r["pearson"], "high")),
            ("Within ±5 EF points ↑", [f"{100 * x:.1f}%" for x in r["within5"]], best_of(r["within5"], "high")),
            ("AUROC, EF < 50 / EF < 40 ↑", [f"{a:.3f} / {b:.3f}" for a, b in zip(r["auc50"], r["auc40"])],
             best_of(r["auc40"], "high")),
            ("Bland-Altman bias (limits width)", [f"{a:+.2f} ({b:.1f})" for a, b in zip(r["bias"], r["loa"])], None),
            ("MAE increase, frames shuffled", [f"{x:+.2f}" for x in r["shuffle"]], None),
            ("Frozen ED / ES probe error, frames ↓", [f"{a:.2f} / {b:.2f}" for a, b in zip(r["ed"], r["es"])],
             best_of(np.add(r["ed"], r["es"]), "low")),
        ]
        ax = fig.add_axes([0, 0, 1, 1])
        table(ax, [0.085, 0.075, 0.83, y - 0.045 - 0.075], [(a, b) for a, b, _ in rows], cols,
              [c for _, _, c in rows], fs=8.3, label_w=0.33)
        footer(fig, 1)
        pdf.savefig(fig)
        plt.close(fig)
        # ---------------------------------------------------------------- page 2
        fig = plt.figure(figsize=(8.27, 11.69))
        ax = fig.add_axes([0, 0, 1, 1])
        rows2 = [
            ("Cosine of consecutive features", f3(r["cos"]), None),
            ("Autocorrelation peak (periodicity)", f3(r["acf"]), None),
            ("EF SD across clips of one video ↓", f2(r["clip_sd"]), best_of(r["clip_sd"], "low")),
            ("Training time, minutes", [f"{x:.1f}" for x in r["train_min"]], None),
            ("Inference per video, ms", f2(r["ms"]), None),
        ]
        table(ax, [0.085, 0.775, 0.83, 0.175], [(a, b) for a, b, _ in rows2], cols, [c for _, _, c in rows2], fs=8.3,
              label_w=0.33)
        fig.text(0.085, 0.745, "Clip-length sweep, MAE (trained at T = 32, evaluated at each T):", fontsize=10.4,
                 fontweight="bold", color=INK, va="top")
        Ts = ("8", "16", "32", "64", "128")
        sw = [(MODELS[i][0].replace("\n", " "), [f"{r['sweep'][T][i]:.3f}" for T in Ts]) for i in range(len(MODELS))]
        bsw = [None] * len(sw)
        table(ax, [0.085, 0.585, 0.83, 0.14], sw, ["T"] + list(Ts), bsw, fs=8.3, label_w=0.40)
        y = 0.555
        fig.text(0.085, y, "Reading the results", fontsize=13.5, fontweight="bold", color=INK, va="top")
        y -= 0.034
        y = para(fig, y, f"sync goes from {r['mae'][1]:.3f} to {r['mae'][0]:.3f} MAE (paired difference "
                 f"{d_prev[0]:+.3f}, 95% CI [{d_prev[1]:+.3f}, {d_prev[2]:+.3f}], {fmt_p(d_prev[3])}).",
                 bold_lead="Effect of the multi-rate input:")
        y = para(fig, y, f"new sync − tuned BiGRU {d_gru[0]:+.3f} (95% CI [{d_gru[1]:+.3f}, {d_gru[2]:+.3f}], "
                 f"{fmt_p(d_gru[3])}). The BiGRU receives the same four streams ({r['mae'][2]:.3f} MAE), so this "
                 "difference isolates the temporal block.", bold_lead="Against the baseline on the same input:")
        y = para(fig, y, "paired bootstrap over videos (10,000 resamples) of the seed-averaged absolute errors; "
                 "negative differences favour the new sync model.", bold_lead="Statistics:")
        y = para(fig, y, "training time is the median epoch time (training plus validation pass) × the number of "
                 "epochs, on cached features, RTX 3050 laptop GPU; feature caching is excluded. Inference time is the "
                 "temporal model and head only, 4 clips; the shared frozen encoder is excluded and runs four times "
                 "per frame for the multi-rate input instead of once.", bold_lead="Cost:")
        y = para(fig, y, "all numbers are from the validation set, which was also used to choose the input streams "
                 "and the baseline settings, so they are optimistic for every model. The test set has not been "
                 "evaluated for these models.", bold_lead="Limits:")
        y -= 0.01
        y = para(fig, y, "Data: EchoNet-Dynamic, Stanford AIMI, used under its research use agreement "
                 "(doi:10.71718/yqp5-y078). Encoder: PanEcho (Holste et al., JAMA 2025), weights under "
                 "CC BY-NC-SA 4.0.", fs=9)
        footer(fig, 2)
        pdf.savefig(fig)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"C:\Users\SHLOK\Desktop\AI\project\Multirate_Sync_Report.pdf")
    a = ap.parse_args()
    r = collect()
    print(json.dumps({k: v for k, v in r.items()}, indent=1, default=str))
    build(r, a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
