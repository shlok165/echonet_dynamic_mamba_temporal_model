"""Writes E:/echo_project/paper_ieee/final_test_table.tex from results/test_final.json (aggregates only)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiac import config  # noqa: E402

d = json.loads((config.RESULTS / "test_final.json").read_text())
M = d["models"]
ORDER = ("sync", "bigru", "mamba")
LOWER = {"MAE", "MSE", "RMSE", "MAPE"}


def row(name, key, fmt, best=None, scale=1.0):
    vals = [M[m].get(key) for m in ORDER]
    if any(v is None for v in vals):
        return f"{name} & " + " & ".join("--" for _ in ORDER) + r" \\"
    vals = [v * scale for v in vals]
    b = None
    if best == "min":
        b = min(range(3), key=lambda i: vals[i])
    elif best == "max":
        b = max(range(3), key=lambda i: vals[i])
    elif best == "abs":
        b = min(range(3), key=lambda i: abs(vals[i]))
    cells = []
    for i, v in enumerate(vals):
        s = fmt.format(v)
        cells.append(r"\textbf{" + s + "}" if i == b else s)
    return f"{name} & " + " & ".join(cells) + r" \\"


def pair(name, k1, k2, fmt, scale=1.0):
    cells = []
    for m in ORDER:
        a, b = M[m].get(k1), M[m].get(k2)
        cells.append("--" if a is None else f"{fmt.format(a * scale)} / {fmt.format(b * scale)}")
    return f"{name} & " + " & ".join(cells) + r" \\"


def lst(name, key, fmt):
    cells = []
    for m in ORDER:
        v = M[m].get(key)
        cells.append("--" if v is None else " / ".join(fmt.format(x) for x in v))
    return f"{name} & " + " & ".join(cells) + r" \\"


L = [r"\begin{table*}[t]", r"\centering",
     r"\caption{Official TEST split ($n = " + str(d["n"]) + r"$), final configuration (multi-rate input, R20-last, end-of-training weights; "
     r"the single reserved test evaluation). Accuracy rows: mean over seeds " + f"{d['seeds'][0]}--{d['seeds'][-1]}" +
     r" (" + str(len(d["seeds"])) + r" seeds) at $T = 32$, 4 clips; temporal, consistency, clip-length and frame-order rows: "
     r"seeds 0--2. Best of the three in bold.}",
     r"\label{tab:testfinal}", r"\footnotesize", r"\setlength{\tabcolsep}{5pt}",
     r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
     r"Metric & Sync (proposed, 2.29\,M) & BiGRU (baseline, 1.74\,M) & BiMamba (1.73\,M) \\", r"\midrule",
     r"\multicolumn{4}{@{}l}{\textit{EF accuracy}} \\",
     row(r"MAE $\downarrow$", "MAE", "{:.3f}", "min"),
     row(r"MSE $\downarrow$", "MSE", "{:.2f}", "min"),
     row(r"RMSE $\downarrow$", "RMSE", "{:.3f}", "min"),
     row(r"$R^2$ $\uparrow$", "R2", "{:.3f}", "max"),
     row(r"MAPE (\%) $\downarrow$", "MAPE", "{:.2f}", "min"),
     row(r"Pearson $r$ $\uparrow$", "Pearson", "{:.3f}", "max"),
     row(r"Spearman $\rho$ $\uparrow$", "Spearman", "{:.3f}", "max"),
     row(r"CCC $\uparrow$", "CCC", "{:.3f}", "max"),
     row(r"Bias (mean signed error)", "bias", "{:+.3f}", "abs"),
     lst(r"Bland--Altman 95\% limits", "BA_loa", "{:+.1f}"),
     row(r"Within $\pm 5$ points (\%) $\uparrow$", "within5", "{:.1f}", "max", 100),
     row(r"Within $\pm 10$ points (\%) $\uparrow$", "within10", "{:.1f}", "max", 100),
     row(r"AUROC, EF $< 40\%$ $\uparrow$", "AUROC_lt40", "{:.3f}", "max"),
     row(r"AUROC, EF $< 50\%$ $\uparrow$", "AUROC_lt50", "{:.3f}", "max"),
     row(r"SD of MAE over seeds", "MAE_sd", "{:.3f}"),
     r"\midrule", r"\multicolumn{4}{@{}l}{\textit{Temporal representation quality (temporal model frozen)}} \\",
     lst(r"ED / ES error, probe on $Z_t$ (frames) $\downarrow$", "probe_Z_ED_ES", "{:.2f}"),
     lst(r"\quad reference: probe on $F_t$", "probe_F_ED_ES", "{:.2f}"),
     lst(r"\quad reference: window centre", "probe_window_centre_ED_ES", "{:.2f}"),
     row(r"Autocorrelation peak of $Z_t$ (periodicity)", "autocorr_peak", "{:.3f}"),
     r"\midrule", r"\multicolumn{4}{@{}l}{\textit{Temporal consistency}} \\",
     row(r"Cosine$(Z_t, Z_{t+1})$", "cosine_smoothness", "{:.3f}"),
     row(r"EF SD across clips of a video $\downarrow$", "ef_sd_across_clips", "{:.2f}", "min"),
     r"\midrule", r"\multicolumn{4}{@{}l}{\textit{Frame order}} \\",
     row(r"MAE with shuffled frames", "shuffled_MAE", "{:.2f}"),
     r"\midrule", r"\multicolumn{4}{@{}l}{\textit{Clip length (MAE; trained at $T = 32$)}} \\"]
for T in ("8", "16", "32", "64", "128"):
    cells = []
    vals = [M[m].get("by_T_MAE", {}).get(T) for m in ORDER]
    b = min((i for i in range(3) if vals[i] is not None), key=lambda i: vals[i], default=None)
    for i, v in enumerate(vals):
        s = "--" if v is None else f"{v:.3f}"
        cells.append(r"\textbf{" + s + "}" if i == b else s)
    L.append(f"$T = {T}$ & " + " & ".join(cells) + r" \\")
L += [r"\midrule", r"\multicolumn{4}{@{}l}{\textit{Efficiency}} \\",
      row(r"Inference, ms per video (4 clips)", "infer_ms_per_video", "{:.2f}", "min"),
      row(r"Peak inference memory (GiB)", "infer_peak_gib", "{:.3f}", "min"),
      r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
p = d["paired"]
s1, s2 = p["sync_minus_bigru"], p["sync_minus_mamba"]
L += ["", "% paired results", r"\newcommand{\testpairs}{Sync $-$ BiGRU: $\dmae = " + f"{s1['dMAE']:+.3f}" + r"$ (95\% CI $[" +
      f"{s1['ci95'][0]:+.3f}, {s1['ci95'][1]:+.3f}" + r"]$, $p = " + f"{s1['p']:.4f}" + r"$); Sync $-$ BiMamba: $" +
      f"{s2['dMAE']:+.3f}" + r"$ ($[" + f"{s2['ci95'][0]:+.3f}, {s2['ci95'][1]:+.3f}" + r"]$, $p = " + f"{s2['p']:.4f}" +
      r"$; 90\% CI $[" + f"{s2['ci90'][0]:+.3f}, {s2['ci90'][1]:+.3f}" + r"]$, TOST $\pm 0.10$ " +
      ("passes" if s2["tost_0.10"] else "fails") + ")}"]
Path("E:/echo_project/paper_ieee/final_test_table.tex").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L[-3:]))
print("wording vs BiGRU:", d["wording_vs_bigru"])
