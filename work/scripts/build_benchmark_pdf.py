r"""Benchmark-score PDF in the project root: EchoNet-Dynamic EF results of the proposed sync model and every baseline.

Pages: 1 summary (headline test scores, published results for context, notes); 2 Table 1, test accuracy of all
models (comparison_tables.table_accuracy); 3 Figure, test MAE per model; 4 Table 2, validation comparison with the
tuned baselines (3 seeds, paired tests vs sync); 5 Table 3, validation screen of further ideas (seed 0).
Every number is computed here from results/<run>/ (per-video predictions and eval files); nothing is typed in except
the published literature values, which are labelled as reported. No test-set evaluation is run.

Usage: py.cmd scripts\build_benchmark_pdf.py [--out C:\Users\SHLOK\Desktop\AI\project\benchmark_scores.pdf]
"""
import argparse
import datetime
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
from comparison_tables import GRID, INK, INK2, MODELS, MUTED, draw_table, table_accuracy  # noqa: E402
from compare_vs_bigru import errors, paired  # noqa: E402

SYNC_BLUE, BIGRU_ORANGE = "#2a78d6", "#eb6834"      # validated categorical slots used in all project figures
SURFACE = "#ffffff"


def per_video(run, split, T=32):
    """(video ids, video-mean predictions, truth) from results/<run>/<split>_preds_T<T>.npz."""
    d = np.load(config.RESULTS / run / f"{split}_preds_T{T}.npz", allow_pickle=True)
    u, p = M.video_mean(d["vid"], d["pred"])
    _, y = M.video_mean(d["vid"], d["ef"])
    return u, p, y


def seeds_stats(runs, split, T=32):
    """Per-seed metrics, seed-ensemble MAE and (n_seeds, V) absolute errors in compare_vs_bigru.errors order (the
    order every paired bootstrap in the project uses, so p-values match Table 1 and scripts/stats.py)."""
    per, preds, y0, u0 = [], [], None, None
    for r in runs:
        u, p, y = per_video(r, split, T)
        if u0 is not None:
            assert (u == u0).all()
        u0, y0 = u, y
        m = M.regression_metrics(y, p)
        m["AUROC"] = M.auroc((y < 40).astype(int), -p)
        per.append(m)
        preds.append(p)
    ens = float(np.abs(np.mean(preds, 0) - y0).mean())
    return per, ens, errors([r if T == 32 else f"{r}@{T}" for r in runs], split)[1]


def mean_sd(per, key):
    """Mean over seeds and sample SD (ddof 1, as scripts/stats.py)."""
    v = [m[key] for m in per]
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else None)


def s3(name):
    return [f"pe3_{name}_s{s}" for s in range(3)]


# ----------------------------------------------------------------------------- page 1

LITERATURE = [  # (method, venue, reported test MAE, note) - as reported by the authors, not reproduced here
    ("EchoCardMAE", "MICCAI 2025", "3.78", "end-to-end video model, self-supervised pre-training"),
    ("Echo-Vision-FM", "Nature Communications 2025", "3.87", "end-to-end video foundation model"),
    ("EchoNet-Dynamic", "Nature 2020 (Ouyang et al.)", "4.1", "RMSE 5.3, R² 0.81; R(2+1)D, beat-by-beat"),
    ("PanEcho, zero-shot", "JAMA 2025 (Holste et al.)", "5.53", "all 10,032 videos; never trained on EchoNet-Dynamic"),
]


def page_summary(test):
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.patch.set_facecolor(SURFACE)
    t = lambda x, y, s, **k: fig.text(x, y, s, va="top", **k)  # noqa: E731
    t(0.05, 0.95, "Benchmark scores: ejection-fraction regression on EchoNet-Dynamic", fontsize=19,
      fontweight="bold", color=INK)
    t(0.05, 0.905, "Proposed sync temporal block (bidirectional selective SSM with a rotating state) against temporal "
      "baselines on the same frozen PanEcho frame features.", fontsize=10.5, color=INK2)

    # headline numbers: proposed model, best baseline by MAE, reference baseline
    tiles = [("Sync, fixed clock (proposed)", test["sync"], SYNC_BLUE), ("Mamba (baseline)", test["mamba"], MUTED),
             ("BiGRU (baseline)", test["bigru"], BIGRU_ORANGE)]
    for i, (name, (per, ens, _), col) in enumerate(tiles):
        x0 = 0.05 + i * 0.305
        fig.patches.append(plt.Rectangle((x0, 0.655), 0.285, 0.205, transform=fig.transFigure, fc="#f7f7f5",
                                         ec=GRID, lw=0.8))
        fig.patches.append(plt.Rectangle((x0, 0.655), 0.006, 0.205, transform=fig.transFigure, fc=col, ec="none"))
        mae, sd = mean_sd(per, "MAE")
        t(x0 + 0.02, 0.845, name, fontsize=10.5, color=INK2)
        t(x0 + 0.02, 0.815, f"{mae:.3f}", fontsize=30, fontweight="bold", color=INK)
        t(x0 + 0.155, 0.795, f"test MAE\n± {sd:.3f} over 3 seeds", fontsize=8.5, color=INK2, linespacing=1.3)
        t(x0 + 0.02, 0.757, f"RMSE {mean_sd(per, 'RMSE')[0]:.3f}    R² {mean_sd(per, 'R2')[0]:.3f}    "
          f"Pearson {mean_sd(per, 'Pearson')[0]:.3f}\nAUROC (EF < 40%) {mean_sd(per, 'AUROC')[0]:.3f}\n"
          f"3-seed ensemble MAE {ens:.3f}", fontsize=9, color=INK, linespacing=1.55)

    d, lo, hi, p = paired(test["sync"][2], test["bigru"][2])
    dm, lom, him, pm = paired(test["sync"][2], test["mamba"][2])
    t(0.05, 0.632, "Paired test-set differences (seed-averaged per-video absolute errors, 10,000 bootstrap resamples):\n"
      f"sync − BiGRU {d:+.3f} MAE, 95% CI [{lo:+.3f}, {hi:+.3f}], p = {p:.3f};     "
      f"sync − Mamba {dm:+.3f}, CI [{lom:+.3f}, {him:+.3f}], p = {pm:.3f}.", fontsize=9, color=INK, linespacing=1.6)

    # literature context
    t(0.05, 0.57, "Published EchoNet-Dynamic test results (as reported; protocols differ, so only approximate)",
      fontsize=11, fontweight="bold", color=INK)
    ax = fig.add_axes([0.05, 0.385, 0.9, 0.17])
    ax.axis("off")
    tb = ax.table(cellText=[list(r) for r in LITERATURE], colLabels=["method", "publication", "test MAE", "note"],
                  cellLoc="left", loc="upper left", colWidths=[0.17, 0.25, 0.09, 0.49])
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    for (r, c), cl in tb.get_celld().items():
        cl.set_edgecolor(GRID)
        cl.set_linewidth(0.6)
        cl.PAD = 0.03 if c != 3 else 0.012
        if r == 0:
            cl.set_facecolor("#F4F4F2")
            cl.set_text_props(fontweight="bold", color=INK)
        cl.set_height(0.19)

    notes = [
        "Protocol (ours): official split 7,465 / 1,288 / 1,277 videos. Frozen PanEcho ConvNeXt-T image encoder "
        "(27.8M parameters, shared, not trained) on 3-frame stacks; trained temporal block + head ~1.0-1.15M parameters.",
        "Clips of 32 frames at stride 2, loop padding, AdamW lr 1e-3, cosine schedule, 40 epochs, batch 16, weight "
        "EMA 0.999. EF per video = mean over 4 evenly spaced clips. Metrics averaged over 3 seeds.",
        "All design decisions were made on the validation set. The test set was evaluated once for the locked "
        "lineup (Table 1). The tuned baselines and the screen in Tables 2-3 are validation-only.",
        "Contents: p.2 Table 1, test accuracy of all models; p.3 Figure 1, test MAE per model; p.4 Table 2, validation "
        "comparison with tuned baselines; p.5 Table 3, validation screen of further ideas.",
    ]
    t(0.05, 0.36, "\n".join(textwrap.fill(n, 165) for n in notes), fontsize=8.7, color=INK2, linespacing=1.6)
    ack = [
        "Data: EchoNet-Dynamic, Stanford University School of Medicine / Stanford AIMI, used under its research use "
        "agreement; https://doi.org/10.71718/yqp5-y078. No data, labels or per-video predictions are reproduced here.",
        "PanEcho weights (Holste et al., JAMA 2025) are licensed CC BY-NC-SA 4.0. Table 3 includes experiments with "
        "EchoPrime: The Software used in this research was created by Milos Vukadinovic, Bryan He, and David Ouyang of "
        "Cedars-Sinai Medical Center. © 2024 Cedars-Sinai Medical Center. (Academic research use only.)",
        f"Generated {datetime.date.today():%Y-%m-%d} by work/scripts/build_benchmark_pdf.py from saved predictions.",
    ]
    t(0.05, 0.15, "\n".join(textwrap.fill(n, 190) for n in ack), fontsize=7.6, color=MUTED, linespacing=1.55)
    return fig


# ----------------------------------------------------------------------------- page 3

def page_figure():
    """Dot plot: test MAE per model, seed range, seed-ensemble MAE; proposed and BiGRU highlighted."""
    rows = []
    for name, _, runs, T, _, _ in MODELS:
        if not all((config.RESULTS / r / f"test_preds_T{T}.npz").exists() for r in runs):
            continue
        per, ens, _ = seeds_stats(runs, "test", T)
        maes = [m["MAE"] for m in per]
        rows.append((name.replace("\n", " "), float(np.mean(maes)), min(maes), max(maes), ens, len(runs)))
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    fig.patch.set_facecolor(SURFACE)
    fig.subplots_adjust(left=0.2, right=0.95, top=0.8, bottom=0.1)
    y = np.arange(len(rows))[::-1]
    for yi, (name, m, lo, hi, ens, n) in zip(y, rows):
        col = SYNC_BLUE if name.startswith("sync fixed") else BIGRU_ORANGE if name == "BiGRU" else MUTED
        if n > 1:
            ax.plot([lo, hi], [yi, yi], color=col, lw=2, solid_capstyle="round", zorder=2)
            ax.scatter([ens], [yi], s=70, marker="D", facecolor=SURFACE, edgecolor=col, linewidth=1.8, zorder=3)
        ax.scatter([m], [yi], s=80, color=col, edgecolor=SURFACE, linewidth=2, zorder=4)
        if col != MUTED:
            ax.annotate(f"{m:.3f}", (max(hi, m), yi), xytext=(10, 0), textcoords="offset points", va="center",
                        fontsize=9.5, color=INK, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=10, color=INK)
    ax.set_xlabel("test MAE (EF percentage points), lower is better", fontsize=10, color=INK2)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK2, length=0)
    ax.set_xlim(3.9, max(r[3] for r in rows) + 0.15)
    h = [plt.Line2D([], [], marker="o", ls="", color=INK2, ms=8, label="mean of 3 seeds (single model)"),
         plt.Line2D([], [], color=INK2, lw=2, label="range over seeds"),
         plt.Line2D([], [], marker="D", ls="", mfc=SURFACE, mec=INK2, mew=1.8, ms=7,
                    label="3-seed ensemble (averaged predictions)")]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=3, frameon=False, fontsize=9.5,
              labelcolor=INK2)
    fig.text(0.02, 0.95, "Figure 1. Test MAE of every model", fontsize=14, fontweight="bold", color=INK, va="top")
    fig.text(0.02, 0.91, "EchoNet-Dynamic test set (1,277 videos), 4 clips per video. Blue: proposed sync (fixed "
             "clock); orange: BiGRU baseline; grey: other variants and baselines.\nThe PanEcho ridge probe and "
             "zero-shot model are single runs (no seed range or ensemble).", fontsize=9.5, color=INK2, va="top",
             linespacing=1.5)
    return fig


# ----------------------------------------------------------------------------- page 4

FAIR = [  # validation lineup with the tuned baselines (3 seeds each)
    ("sync fixed\n(proposed)", "proposed", s3("sync_novol_fixed_ema")),
    ("Mamba\ninput dropout 0.2", "baseline", s3("mamba_ind2_ema")),
    ("Mamba", "baseline", s3("mamba_ema")),
    ("BiGRU\ndropout 0.1", "baseline", s3("bigru_drop1_ema")),
    ("BiGRU", "baseline", s3("bigru_ema")),
]


def page_fair():
    st = {name: seeds_stats(runs, "val") for name, _, runs in FAIR}
    ref = st[FAIR[0][0]][2]
    keys = [("MAE (mean of seeds) ↓", "MAE", "low"), ("RMSE ↓", "RMSE", "low"), ("R² ↑", "R2", "high"),
            ("Pearson r ↑", "Pearson", "high"), ("AUROC, EF < 40% ↑", "AUROC", "high")]
    rows = ["seeds", "MAE SD over seeds"] + [k[0] for k in keys] + [
        "3-seed ensemble MAE ↓", "sync − model, MAE ↓", "  95% CI", "  p (paired bootstrap)"]
    cells = [[] for _ in rows]
    for name, _, runs in FAIR:
        per, ens, err = st[name]
        cells[0].append((str(len(runs)), None))
        cells[1].append((f"{mean_sd(per, 'MAE')[1]:.3f}", None))
        for i, (_, k, _) in enumerate(keys):
            v = mean_sd(per, k)[0]
            cells[2 + i].append((f"{v:.3f}", v))
        cells[-4].append((f"{ens:.3f}", ens))
        if name == FAIR[0][0]:
            cells[-3].append(("reference", None))
            cells[-2].append(("—", None))
            cells[-1].append(("—", None))
            continue
        d, lo, hi, p = paired(ref, err)
        cells[-3].append((f"{d:+.3f}", None))
        cells[-2].append((f"[{lo:+.3f}, {hi:+.3f}]", None))
        cells[-1].append((f"{p:.3f}", None))
    better = [None, None] + [k[2] for k in keys] + ["low", None, None, None]
    notes = ["Validation set (1,288 videos), 4 clips per video, same frozen PanEcho features and training recipe for every "
             "model. Dropout settings of the baselines were chosen on validation (seed 0) by the same screen as Table 3; "
             "sync gains nothing from dropout.",
             "Negative 'sync − model' = sync has the lower error. Paired statistics over videos with seed-averaged absolute "
             "errors. These tuned baselines have not been evaluated on the test set.",
             "Bold = best in the row."]
    return draw_table("Table 2. Validation comparison with tuned baselines",
                      "Same features and recipe; a little regularisation lets Mamba and BiGRU close most of the gap.",
                      rows, [(n, g) for n, g, _ in FAIR], cells, better, notes, size=(14, 8.27), fs=9.2, label_w=0.2)


# ----------------------------------------------------------------------------- page 5

SCREEN = [  # (idea, {column: run}) - VAL, seed 0
    ("reference: frozen PanEcho 3-frame features", {"sync": "pe3_sync_novol_fixed_ema_s0", "bigru": "pe3_bigru_ema_s0",
                                                    "mamba": "pe3_mamba_ema_s0"}),
    ("+ EchoPrime window features (fused)", {"sync": "pe3ep_sync_novol_fixed_ema_s0", "bigru": "pe3ep_bigru_ema_s0",
                                             "mamba": "pe3ep_mamba_ema_s0"}),
    ("EchoPrime window features only", {"sync": "ep_sync_fixed_win_ema_s0", "bigru": "ep_bigru_ema_s0"}),
    ("input-feature dropout 0.2", {"sync": "pe3_sync_fx_ind2_ema_s0", "bigru": "pe3_bigru_ind2_ema_s0",
                                   "mamba": "pe3_mamba_ind2_ema_s0"}),
    ("input-feature dropout 0.4", {"sync": "pe3_sync_fx_ind4_ema_s0", "bigru": "pe3_bigru_ind4_ema_s0"}),
    ("layer dropout 0.1 (sync residual / GRU between layers)", {"sync": "pe3_sync_fx_drop1_ema_s0",
                                                                 "bigru": "pe3_bigru_drop1_ema_s0"}),
    ("head dropout 0.3", {"sync": "pe3_sync_fx_hd3_ema_s0", "bigru": "pe3_bigru_hd3_ema_s0"}),
    ("2 pixel-augmented copies of the training features", {"sync": "pe3_sync_novol_fixed_emaaug2_s0",
                                                           "bigru": "pe3_bigru_emaaug2_s0"}),
    ("4 pixel-augmented copies of the training features", {"sync": "pe3_sync_novol_fixed_emaaug4_s0",
                                                           "bigru": "pe3_bigru_emaaug4_s0"}),
    ("25% of the training videos", {"sync": "pe3_sync_novol_fixed_emasub25_s0", "bigru": "pe3_bigru_emasub25_s0",
                                    "mamba": "pe3_mamba_ind2_emasub25_s0*"}),
    ("10% of the training videos", {"sync": "pe3_sync_novol_fixed_emasub10_s0", "bigru": "pe3_bigru_emasub10_s0",
                                    "mamba": "pe3_mamba_ind2_emasub10_s0*"}),
    ("single-frame features (no 3-frame stacks)", {"sync": "pe_sync_novol_fixed_ema_s0", "bigru": "pe_bigru_ema_s0",
                                                   "mamba": "pe_mamba_ind2_ema_s0*"}),
    ("fine-tune PanEcho stage 4 + per-clip pixel augmentation", {"sync": "ft_sync_novol_fixed_ftaug_s0",
                                                                 "bigru": "ft_bigru_drop1_ftaug_s0†"}),
]


def val_mae(run):
    ev = json.load(open(config.RESULTS / run / "eval_VAL.json"))
    return ev["by_T"]["32"]["ef"]["MAE"]


def page_screen():
    cols = [("sync fixed", "proposed", "sync"), ("BiGRU", "baseline", "bigru"), ("Mamba", "baseline", "mamba")]
    rows, cells = [], []
    for idea, runs in SCREEN:
        rows.append(idea)
        row = []
        for _, _, key in cols:
            r = runs.get(key)
            if r is None:
                row.append(("not run", None))
                continue
            mark = r[-1] if r[-1] in "*†" else ""
            v = val_mae(r.rstrip("*†"))
            row.append((f"{v:.3f}{mark}", v))
        cells.append(row)
    notes = ["Validation MAE (1,288 videos, 4 clips per video), seed 0, same recipe as the reference row unless stated. "
             "Bold = lowest in the row. Seed-to-seed SD is about 0.02-0.05, so differences below ~0.05 are within noise.",
             "* Mamba with input dropout 0.2.   † BiGRU with dropout 0.1.   EchoPrime-only rows use sequences of 16 "
             "window embeddings (one per 8 frames). Fine-tuning: 5 epochs from the frozen-feature model, best epoch = 0.",
             f"Outcome: no idea gives sync a gain over its reference ({val_mae(SCREEN[0][1]['sync']):.3f}); several help "
             "the baselines, which is why Table 2 compares against tuned baselines."]
    return draw_table("Table 3. Validation screen of further ideas (seed 0)",
                      "Encoder, regularisation, augmentation, data-size and fine-tuning changes, applied to every model.",
                      rows, [(c[0], c[1]) for c in cols], cells, ["low"] * len(rows), notes, size=(14, 8.27), fs=9.2,
                      label_w=0.36)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(config.PROJECT / "benchmark_scores.pdf"))
    ap.add_argument("--png-dir", default=None, help="also save every page as page<k>.png here (preview)")
    a = ap.parse_args()
    test = {"sync": seeds_stats(s3("sync_novol_fixed_ema"), "test"), "mamba": seeds_stats(s3("mamba_ema"), "test"),
            "bigru": seeds_stats(s3("bigru_ema"), "test")}
    with PdfPages(a.out) as pdf:
        for k, make in enumerate((lambda: page_summary(test), lambda: table_accuracy("test"), page_figure, page_fair,
                                  page_screen), 1):
            fig = make()
            pdf.savefig(fig)
            if a.png_dir:
                fig.savefig(Path(a.png_dir) / f"page{k}.png", dpi=90)
            plt.close(fig)
        info = pdf.infodict()
        info["Title"] = "Benchmark scores: EF regression on EchoNet-Dynamic"
        info["Subject"] = "Sync temporal block vs baselines on frozen PanEcho features"
    print("wrote", a.out)


if __name__ == "__main__":
    main()
