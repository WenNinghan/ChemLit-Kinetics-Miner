"""Render print-native WRM-style figures (600 DPI, 194 mm width) for ChemLit-Kinetics-Miner."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chemlit_miner import editorial_style as es
from chemlit_miner.chem_validator import SMOLUCHOWSKI_AQUEOUS_LIMIT


def build_live_llm_and_holdout_figure(live: dict, out_path: Path) -> None:
    """3-panel WRM figure: (a) 48-excerpt stages + zero-registry limit, (b) 16-excerpt holdout, (c) paired CIs."""
    es.apply_editorial_rc()
    fig = plt.figure(figsize=(194.0 * es.MM, 146.0 * es.MM))

    ax_a = fig.add_axes([0.145, 0.555, 0.325, 0.305])
    ax_b = fig.add_axes([0.655, 0.555, 0.315, 0.330])
    ax_c = fig.add_axes([0.315, 0.085, 0.655, 0.350])

    # --- (a) 48-excerpt live LLM stages & zero-registry name-only drop ---
    es.style_panel_horizontal(ax_a)
    es.add_panel_header(ax_a, "a", "48-excerpt F1 by stage (%)", x_title=0.14, y=1.24)

    models_order = [("qwen3.8-flash", "Qwen3.8"), ("glm-5.3-flash", "GLM-5.3"), ("deepseek-flash", "DeepSeek")]
    m_std = {m["model"]: m["stages"] for m in live["models"]}
    m_zreg = {m["model"]: m["stages"] for m in live["models_48_strict_zero_registry"]}

    yi = np.arange(len(models_order))
    h = 0.20
    for idx in range(len(models_order)):
        if idx % 2 == 1:
            ax_a.axhspan(idx - 0.44, idx + 0.44, color=es.ROW_STRIPE, zorder=0)

    raw_v = [m_std[k]["raw_llm"]["f1"] * 100.0 for k, _ in reversed(models_order)]
    rdk_v = [m_std[k]["llm_rdkit"]["f1"] * 100.0 for k, _ in reversed(models_order)]
    aud_v = [m_std[k]["llm_pure_auditor"]["f1"] * 100.0 for k, _ in reversed(models_order)]
    zrg_v = [m_zreg[k]["llm_pure_auditor"]["f1"] * 100.0 for k, _ in reversed(models_order)]

    ax_a.barh(yi + 1.5 * h, aud_v, height=h, color=es.C_BURGUNDY, label="Auditor")
    ax_a.barh(yi + 0.5 * h, rdk_v, height=h, color=es.C_BLUE, label="+ RDKit")
    ax_a.barh(yi - 0.5 * h, raw_v, height=h, color=es.C_SLATE, label="Raw")
    ax_a.barh(yi - 1.5 * h, zrg_v, height=h, color=es.C_BRONZE, label="No lexicon")

    ax_a.set_yticks(yi)
    ax_a.set_yticklabels([lbl for _, lbl in reversed(models_order)], fontsize=9.2)
    ax_a.set_xlim(0, 108)
    ax_a.set_ylim(-0.55, len(models_order) - 0.45)
    ax_a.set_xlabel("F1 score (%)")
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, fontsize=9.0, columnspacing=0.6, handlelength=1.0)

    # --- (b) 16-excerpt published holdout (0% lexicon overlap, inline SMILES) ---
    es.style_panel_horizontal(ax_b)
    es.add_panel_header(ax_b, "b", "16-excerpt holdout F1 (%)", x_title=0.14, y=1.045)

    h16_det = live["published_unseen_holdout_16"]["deterministic_modes"]
    h16_models = live["published_unseen_holdout_16"]["models"]
    assert len(h16_models) > 0, "Expected at least one LLM family in published_unseen_holdout_16"

    def _mean_h16_f1(stage_k: str) -> float:
        return float(np.mean([m["stages"][stage_k]["f1"] * 100.0 for m in h16_models]))

    rows_b = [
        ("LLM + Auditor", _mean_h16_f1("llm_pure_auditor"), es.C_BURGUNDY, True),
        ("Det. Full", h16_det["full"]["f1"] * 100.0, es.C_TEAL, False),
        ("LLM + RDKit", _mean_h16_f1("llm_rdkit"), es.C_BLUE, False),
        ("LLM Raw", _mean_h16_f1("raw_llm"), es.C_SLATE, False),
        ("Det. + RDKit", h16_det["rdkit_gate"]["f1"] * 100.0, es.C_BRONZE, False),
        ("Det. Baseline", h16_det["baseline"]["f1"] * 100.0, es.C_SLATE, False),
    ]
    nb = len(rows_b)
    for idx, (lbl, val, col, is_hero) in enumerate(rows_b):
        yp = nb - 1 - idx
        bg = es.HERO_WASH if is_hero else (es.ROW_STRIPE if idx % 2 == 1 else "white")
        ax_b.axhspan(yp - 0.42, yp + 0.42, color=bg, zorder=0)
        ax_b.barh([yp], [val], height=0.52, color=col, zorder=3)
        ax_b.text(val + 1.5, yp, f"{val:.1f}", fontsize=9.0, color=es.INK, va="center")

    ax_b.set_yticks(range(nb))
    ax_b.set_yticklabels([r[0] for r in reversed(rows_b)], fontsize=9.2)
    ax_b.set_xlim(0, 118)
    ax_b.set_ylim(-0.55, nb - 0.45)
    ax_b.set_xlabel("Zero-lexicon F1 (%)")

    # --- (c) Excerpt-paired bootstrap 95% CIs & Holm-adjusted Wilcoxon tests ---
    es.style_panel_horizontal(ax_c)
    es.add_panel_header(ax_c, "c", "Paired F1 gains on 48 excerpts (95% bootstrap CI; 0 valid targets lost)", x_title=0.06, y=1.04)

    pc_map = {(c["model"], c["contrast"]): c for c in live["paired_stage_contrasts_48"]}
    c_specs = [
        ("deepseek-flash", "llm_pure_auditor_vs_raw_llm", "DeepSeek: Auditor vs. Raw", es.C_BURGUNDY, True),
        ("qwen3.8-flash", "llm_pure_auditor_vs_raw_llm", "Qwen3.8: Auditor vs. Raw", es.C_BURGUNDY, True),
        ("glm-5.3-flash", "llm_pure_auditor_vs_raw_llm", "GLM-5.3: Auditor vs. Raw", es.C_BURGUNDY, True),
        ("deepseek-flash", "llm_pure_auditor_vs_llm_rdkit", "DeepSeek: Auditor vs. RDKit", es.C_TEAL, False),
        ("qwen3.8-flash", "llm_pure_auditor_vs_llm_rdkit", "Qwen3.8: Auditor vs. RDKit", es.C_TEAL, False),
        ("glm-5.3-flash", "llm_pure_auditor_vs_llm_rdkit", "GLM-5.3: Auditor vs. RDKit", es.C_TEAL, False),
    ]
    nc = len(c_specs)
    max_hi = 0.0
    for idx, (mk, ck, clbl, col, is_hero) in enumerate(c_specs):
        yp = nc - 1 - idx
        rec = pc_map[(mk, ck)]
        obs_v = rec.get("delta_f1_pp_observed", rec.get("delta_f1_pp_mean"))
        lo, hi = rec["delta_f1_pp_95ci"]
        max_hi = max(max_hi, hi)
        ph = rec["wilcoxon_p_holm"]
        bg = es.HERO_WASH if is_hero else (es.ROW_STRIPE if idx % 2 == 1 else "white")
        ax_c.axhspan(yp - 0.44, yp + 0.44, color=bg, zorder=0)
        xerr_lo = max(0.0, obs_v - lo)
        xerr_hi = max(0.0, hi - obs_v)
        ax_c.errorbar([obs_v], [yp], xerr=[[xerr_lo], [xerr_hi]], fmt="o", color=col,
                      markersize=5.2, lw=1.35, capsize=3.0, zorder=4)
        star = "*" if ph < 0.01 else ""
        p_txt = f"p < 0.001{star}" if ph < 0.001 else f"p = {ph:.3f}{star}"
        ax_c.text(hi + 0.6, yp, f"+{obs_v:.1f} pp ({p_txt})", fontsize=9.0, color=es.INK, va="center")

    ax_c.axvline(0.0, color=es.REF_LINE, ls="--", lw=0.9, zorder=2)
    ax_c.set_yticks(range(nc))
    ax_c.set_yticklabels([s[2] for s in reversed(c_specs)], fontsize=9.2)
    ax_c.set_xlim(-1.5, max(29.5, max_hi + 12.5))
    ax_c.set_ylim(-0.55, nc - 0.45)
    ax_c.set_xlabel("Observed paired F1 gain (percentage points; *Holm-adjusted Wilcoxon p < 0.01)")

    es.save_editorial_png(fig, out_path)


def build_pipeline_ablation_figure(bench: dict, live: dict, out_path: Path) -> None:
    """2-panel deterministic ablation with and without internal compound lexicon."""
    es.apply_editorial_rc()
    fig = plt.figure(figsize=(194.0 * es.MM, 84.0 * es.MM))
    ax_a = fig.add_axes([0.155, 0.175, 0.340, 0.655])
    ax_b = fig.add_axes([0.640, 0.175, 0.330, 0.655])

    es.style_panel_horizontal(ax_a)
    es.add_panel_header(ax_a, "a", "With internal lexicon (48)", x_title=0.13, y=1.135)

    p_map = {p["pipeline_mode"]: p for p in bench["pipelines"]}
    modes = [("full", "Full auditor"), ("rdkit_gate", "+ RDKit gate"), ("baseline", "Baseline parse")]
    yi = np.arange(len(modes))
    h = 0.24
    for i in range(len(modes)):
        yp = len(modes) - 1 - i
        ax_a.axhspan(yp - 0.42, yp + 0.42, color=(es.HERO_WASH if i == 0 else (es.ROW_STRIPE if i == 1 else "white")), zorder=0)

    ax_a.barh(yi + h, [p_map[m]["precision"] * 100 for m, _ in reversed(modes)], height=h, color=es.C_TEAL, label="Prec.")
    ax_a.barh(yi, [p_map[m]["recall"] * 100 for m, _ in reversed(modes)], height=h, color=es.C_BLUE, label="Rec.")
    ax_a.barh(yi - h, [p_map[m]["f1"] * 100 for m, _ in reversed(modes)], height=h, color=es.C_BURGUNDY, label="F1")
    ax_a.set_yticks(yi)
    ax_a.set_yticklabels([lbl for _, lbl in reversed(modes)], fontsize=9.2)
    ax_a.set_xlim(0, 108)
    ax_a.set_xlabel("Score (%)")
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=9.0, columnspacing=0.6, handlelength=1.0)

    # (b) Strict zero-registry ablation on the same 48 excerpts
    es.style_panel_horizontal(ax_b)
    es.add_panel_header(ax_b, "b", "No lexicon (strict zero-reg.)", x_title=0.13, y=1.135)
    z_map = live["deterministic_zero_registry_ablation_48"]["strict_zero_registry"]
    for i in range(len(modes)):
        yp = len(modes) - 1 - i
        ax_b.axhspan(yp - 0.42, yp + 0.42, color=(es.HERO_WASH if i == 0 else (es.ROW_STRIPE if i == 1 else "white")), zorder=0)

    ax_b.barh(yi + h, [z_map[m]["precision"] * 100 for m, _ in reversed(modes)], height=h, color=es.C_TEAL, label="Prec.")
    ax_b.barh(yi, [z_map[m]["recall"] * 100 for m, _ in reversed(modes)], height=h, color=es.C_BLUE, label="Rec.")
    ax_b.barh(yi - h, [z_map[m]["f1"] * 100 for m, _ in reversed(modes)], height=h, color=es.C_BURGUNDY, label="F1")
    ax_b.set_yticks(yi)
    ax_b.set_yticklabels([lbl for _, lbl in reversed(modes)], fontsize=9.2)
    ax_b.set_xlim(0, 108)
    ax_b.set_xlabel("Score (%)")
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=9.0, columnspacing=0.6, handlelength=1.0)

    es.save_editorial_png(fig, out_path)


def build_unit_parity_figure(bench: dict, out_path: Path) -> None:
    """2-panel figure: (a) unit normalization log10 k parity, (b) audit status counts."""
    es.apply_editorial_rc()
    fig = plt.figure(figsize=(194.0 * es.MM, 84.0 * es.MM))
    ax_a = fig.add_axes([0.080, 0.175, 0.390, 0.675])
    ax_b = fig.add_axes([0.625, 0.175, 0.345, 0.675])

    es.style_panel_tinted(ax_a)

    traces = bench["audit_trace"]
    xs_v, ys_v, xs_r0, ys_r0, xs_r1, ys_r1, xs_bad, ys_bad = [], [], [], [], [], [], [], []
    for t in traces:
        rk = t.get("reported_log10_k")
        sk = t.get("standardized_k")
        nk = t.get("naive_k")
        if rk is None or sk is None or sk <= 0:
            continue
        l_std = math.log10(sk)
        st = t["status"]
        if st == "VERIFIED":
            xs_v.append(rk)
            ys_v.append(l_std)
        elif st == "AUTO_REPAIRED":
            if nk is not None and nk > 0 and abs(math.log10(nk) - l_std) > 0.15:
                xs_r0.append(rk)
                ys_r0.append(math.log10(nk))
            xs_r1.append(rk)
            ys_r1.append(l_std)
        else:
            xs_bad.append(rk)
            ys_bad.append(l_std)

    n_parity = len(xs_v) + len(xs_r1) + len(xs_bad)
    es.add_panel_header(ax_a, "a", f"Rate-constant log parity (n = {n_parity})", x_title=0.11, y=1.035)

    grid_x = np.linspace(-3.0, 12.0, 100)
    ax_a.plot(grid_x, grid_x, color=es.REF_LINE, ls="--", lw=0.95, zorder=2)
    ax_a.axhline(math.log10(SMOLUCHOWSKI_AQUEOUS_LIMIT), color=es.C_BURGUNDY, ls=":", lw=1.0, zorder=2)
    ax_a.text(-2.6, 10.65, "Diffusion ceiling", fontsize=9.0, color=es.C_BURGUNDY)

    ax_a.scatter(xs_v, ys_v, s=26, color=es.C_TEAL, alpha=0.82, label="Verified", zorder=4)
    ax_a.scatter(xs_r0, ys_r0, s=30, facecolors="white", edgecolors=es.C_BRONZE, linewidths=1.3, label="Raw unit shift", zorder=5)
    ax_a.scatter(xs_r1, ys_r1, s=32, color=es.C_BLUE, marker="D", label="Repaired", zorder=6)
    ax_a.scatter(xs_bad, ys_bad, s=38, color=es.C_BURGUNDY, marker="x", linewidths=1.5, label="Rejected", zorder=7)

    ax_a.set_xlim(-3.0, 12.2)
    ax_a.set_ylim(-3.0, 12.5)
    ax_a.set_xticks([-2, 2, 6, 10])
    ax_a.set_yticks([-2, 2, 6, 10])
    ax_a.set_xlabel(r"Reported $\log_{10} k$")
    ax_a.set_ylabel(r"Standardized $\log_{10} k$ ($\mathrm{M^{-1}s^{-1}}$)")
    ax_a.legend(loc="lower right", fontsize=9.0, handletextpad=0.3)

    # (b) Candidate audit disposition counts across all parsed candidates (with conservation assertion!)
    es.style_panel_horizontal(ax_b)
    es.add_panel_header(ax_b, "b", f"Candidate audit outcomes (n = {len(traces)})", x_title=0.12, y=1.035)
    counts = defaultdict(int)
    for t in traces:
        counts[t["status"]] += 1
    disp_rows = [
        ("Verified clean", counts.get("VERIFIED", 0), es.C_TEAL, False),
        ("Auto-repaired", counts.get("AUTO_REPAIRED", 0), es.C_BLUE, True),
        ("Rejected trap", counts.get("FLAGGED_ERROR", 0), es.C_BURGUNDY, True),
    ]
    total_disp = sum(cnt for _, cnt, _, _ in disp_rows)
    assert total_disp == len(traces), (
        f"Audit disposition count mismatch: sum={total_disp} != len(traces)={len(traces)} (keys={dict(counts)})"
    )
    assert counts.get("FLAGGED_ERROR", 0) > 0, "Expected FLAGGED_ERROR traps > 0 in audit_trace"
    nd = len(disp_rows)
    max_cnt = max((cnt for _, cnt, _, _ in disp_rows), default=1)
    for i, (lbl, cnt, col, hi_w) in enumerate(disp_rows):
        yp = nd - 1 - i
        ax_b.axhspan(yp - 0.40, yp + 0.40, color=(es.HERO_WASH if hi_w else "white"), zorder=0)
        ax_b.barh([yp], [cnt], height=0.48, color=col, zorder=3)
        ax_b.text(cnt + max(1.2, max_cnt * 0.025), yp, f"{cnt}", fontsize=9.2, color=es.INK, va="center")

    ax_b.set_yticks(range(nd))
    ax_b.set_yticklabels([r[0] for r in reversed(disp_rows)], fontsize=9.2)
    ax_b.set_xlim(0, max(72, int(max_cnt * 1.24)))
    ax_b.set_ylim(-0.55, nd - 0.45)
    ax_b.set_xlabel("Candidate records")

    es.save_editorial_png(fig, out_path)


def build_speciation_figure(out_path: Path) -> None:
    """2-panel Henderson-Hasselbalch speciation curves: (a) monoprotic phenol, (b) diprotic ampholyte."""
    es.apply_editorial_rc()
    fig = plt.figure(figsize=(194.0 * es.MM, 84.0 * es.MM))
    ax_a = fig.add_axes([0.080, 0.175, 0.395, 0.680])
    ax_b = fig.add_axes([0.575, 0.175, 0.395, 0.680])

    phs = np.linspace(3.0, 11.0, 200)
    # (a) Triclosan ozonation: pKa = 7.90, k_HA = 13, k_A- = 3.8e7
    es.style_panel_tinted(ax_a)
    es.add_panel_header(ax_a, "a", r"Monoprotic phenol ($\mathrm{p}K_a = 7.90$)", x_title=0.11, y=1.035)
    pka = 7.90
    a1 = 1.0 / (1.0 + 10.0 ** (pka - phs))
    k_app = (1.0 - a1) * 13.0 + a1 * 3.8e7
    ax_a.plot(phs, np.log10(k_app), color=es.C_TEAL, lw=2.0, label=r"$k_{\mathrm{app}}(\mathrm{pH})$")
    ax_a.axvline(pka, color=es.REF_LINE, ls=":", lw=0.9)

    # Swapped table point (pH=7.90, log k=6.63) -> repaired (pH=7.00, log k=6.63); incompatible trap (pH=5.0, log k=7.1)
    ax_a.scatter([7.90], [6.63], s=44, facecolors="white", edgecolors=es.C_BRONZE, linewidths=1.5, zorder=5, label="Swapped pH/pKa")
    ax_a.scatter([7.00], [6.63], s=46, color=es.C_BLUE, marker="D", zorder=6, label="Unswapped (pH 7.0)")
    ax_a.annotate("", xy=(7.06, 6.63), xytext=(7.84, 6.63),
                  arrowprops=dict(arrowstyle="->", color=es.C_BLUE, lw=1.2))
    ax_a.scatter([5.00], [7.10], s=48, color=es.C_BURGUNDY, marker="x", linewidths=1.6, zorder=6, label="Speciation trap")

    ax_a.set_xlim(3.0, 11.0)
    ax_a.set_ylim(0.8, 8.5)
    ax_a.set_xticks([4, 6, 8, 10])
    ax_a.set_xlabel("Solution pH")
    ax_a.set_ylabel(r"$\log_{10} k_{\mathrm{app}}$ ($\mathrm{M^{-1}s^{-1}}$)")
    ax_a.legend(loc="lower right", fontsize=9.0, handletextpad=0.3)

    # (b) Diprotic sulfonamide (Sulfamethoxazole: pKa1=1.6, pKa2=5.7; k0=50, k1=4.2e4, k2=2.6e6)
    es.style_panel_tinted(ax_b)
    es.add_panel_header(ax_b, "b", r"Diprotic sulfonamide ($\mathrm{p}K_{a2} = 5.70$)", x_title=0.11, y=1.035)
    phs2 = np.linspace(1.0, 10.0, 220)
    h_ion = 10.0 ** (-phs2)
    ka1, ka2 = 10.0 ** (-1.6), 10.0 ** (-5.7)
    denom = h_ion ** 2 + ka1 * h_ion + ka1 * ka2
    al0 = (h_ion ** 2) / denom
    al1 = (ka1 * h_ion) / denom
    al2 = (ka1 * ka2) / denom
    k_dip = al0 * 50.0 + al1 * 4.2e4 + al2 * 2.6e6
    ax_b.plot(phs2, np.log10(k_dip), color=es.C_TEAL, lw=2.0, label="Diprotic law")
    ax_b.plot(phs2, np.log10(al0 * 50.0 + 1e-9), color=es.C_SLATE, ls="--", lw=1.2, label=r"$\alpha_0 k_{\mathrm{H_2A^+}}$")
    ax_b.plot(phs2, np.log10(al1 * 4.2e4 + 1e-9), color=es.C_BLUE, ls="-.", lw=1.3, label=r"$\alpha_1 k_{\mathrm{HA}}$")
    ax_b.plot(phs2, np.log10(al2 * 2.6e6 + 1e-9), color=es.C_BURGUNDY, ls=":", lw=1.4, label=r"$\alpha_2 k_{\mathrm{A^-}}$")

    ax_b.set_xlim(1.0, 10.0)
    ax_b.set_ylim(1.2, 7.0)
    ax_b.set_xticks([2, 4, 6, 8, 10])
    ax_b.set_xlabel("Solution pH")
    ax_b.set_ylabel(r"$\log_{10} k_{\mathrm{app}}$ ($\mathrm{M^{-1}s^{-1}}$)")
    ax_b.legend(loc="upper left", fontsize=9.0, ncol=1, handlelength=1.3)

    es.save_editorial_png(fig, out_path)


def build_taxonomy_figure(csv_path: Path, out_path: Path) -> None:
    """2-panel figure from results/error_breakdown.csv: (a) family x failure heatmap, (b) caught totals."""
    es.apply_editorial_rc()
    fig = plt.figure(figsize=(194.0 * es.MM, 88.0 * es.MM))
    ax_a = fig.add_axes([0.165, 0.195, 0.380, 0.665])
    ax_b = fig.add_axes([0.665, 0.195, 0.305, 0.665])

    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    fams = ["Phenols", "Sulfonamides", "Beta-blockers", "Amines", "Triazines", "Olefins"]
    cats = ["Structure", "Units/OCR", "Speciation", "Physics", "Prose"]

    def _map_cat(fm: str) -> str:
        if "VALENCE" in fm:
            return "Structure"
        if "UNIT" in fm or "OCR" in fm or "PSEUDO" in fm or "LOG_K" in fm:
            return "Units/OCR"
        if "SPECIATION" in fm or "PH_PKA" in fm:
            return "Speciation"
        if "DIFFUSION" in fm or "KELVIN" in fm:
            return "Physics"
        return "Prose"

    mat = np.zeros((len(fams), len(cats)), dtype=int)
    c_base = defaultdict(int)
    c_rdk = defaultdict(int)
    c_full = defaultdict(int)
    for r in rows:
        if r["failure_mode"] == "CLEAN_GOLD_FAILURE":
            continue
        if r["compound_class"] not in fams:
            continue
        fi = fams.index(r["compound_class"])
        cat = _map_cat(r["failure_mode"])
        ci = cats.index(cat)
        n_occ = int(r["total_occurrences"])
        mat[fi, ci] += n_occ
        c_base[cat] += int(r["caught_baseline"])
        c_rdk[cat] += int(r["caught_rdkit_gate"])
        c_full[cat] += int(r["caught_full_miner"])

    es.style_panel_clean_heatmap(ax_a)
    es.add_panel_header(ax_a, "a", "Constructed traps & repairs", x_title=0.13, y=1.04)
    ax_a.imshow(mat, cmap=es.get_wine_cmap(), vmin=0, vmax=6, aspect="auto")
    for fi in range(len(fams)):
        for ci in range(len(cats)):
            v = int(mat[fi, ci])
            ax_a.text(ci, fi, str(v), ha="center", va="center", fontsize=9.2,
                      color=("white" if v >= 4 else es.INK))
    for k in range(len(fams) + 1):
        ax_a.axhline(k - 0.5, color="white", lw=1.8)
    for k in range(len(cats) + 1):
        ax_a.axvline(k - 0.5, color="white", lw=1.8)
    ax_a.set_xticks(range(len(cats)))
    ax_a.set_xticklabels(cats, fontsize=9.0, rotation=22, ha="right")
    ax_a.set_yticks(range(len(fams)))
    ax_a.set_yticklabels(fams, fontsize=9.2)

    # (b) Caught counts by stage across the 5 categories
    es.style_panel_horizontal(ax_b)
    es.add_panel_header(ax_b, "b", "Caught by stage", x_title=0.15, y=1.135)
    yi = np.arange(len(cats))
    h = 0.28
    for i in range(len(cats)):
        if i % 2 == 1:
            ax_b.axhspan(i - 0.42, i + 0.42, color=es.ROW_STRIPE, zorder=0)
    ax_b.barh(yi + h * 0.5, [c_full[c] for c in reversed(cats)], height=h, color=es.C_BURGUNDY, label="Full")
    ax_b.barh(yi - h * 0.5, [c_rdk[c] for c in reversed(cats)], height=h, color=es.C_BLUE, label="+ RDKit")
    ax_b.set_yticks(yi)
    ax_b.set_yticklabels(list(reversed(cats)), fontsize=9.2)
    ax_b.set_xlim(0, 22)
    ax_b.set_xlabel("Cases caught")
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=9.0, columnspacing=0.7, handlelength=1.0)

    es.save_editorial_png(fig, out_path)


def main() -> None:
    bench = json.loads((ROOT / "results" / "miner_benchmark.json").read_text(encoding="utf-8"))
    live = json.loads((ROOT / "results" / "live_llm_miner_benchmark.json").read_text(encoding="utf-8"))
    csv_path = ROOT / "results" / "error_breakdown.csv"

    build_live_llm_and_holdout_figure(live, ROOT / "assets" / "live_llm_and_unseen_holdout.png")
    build_pipeline_ablation_figure(bench, live, ROOT / "assets" / "pipeline_ablation_f1_hallucination.png")
    build_unit_parity_figure(bench, ROOT / "assets" / "unit_and_pH_consistency_audit.png")
    build_speciation_figure(ROOT / "assets" / "speciation_physics_verification.png")
    build_taxonomy_figure(csv_path, ROOT / "assets" / "provenance_error_taxonomy.png")


if __name__ == "__main__":
    main()
