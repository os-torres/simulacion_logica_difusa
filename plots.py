"""
plots.py
--------
Visualizaciones matplotlib para el sistema de confort térmico (6 variables).
Cada función retorna un objeto Figure listo para st.pyplot().
"""

from __future__ import annotations

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from membership_funcs import evaluate_mf_array, INPUT_VARS

matplotlib.rcParams.update({
    "font.family":    "DejaVu Sans",
    "font.size":      9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
})

# 7 colores alineados con los 7 conjuntos del PMV
_COLORS = [
    "#1565C0",  # Muy frío  — azul oscuro
    "#42A5F5",  # Fresco    — azul claro
    "#80DEEA",  # Lig.fresco — celeste
    "#66BB6A",  # Neutro    — verde
    "#FFCA28",  # Lig.cal.  — amarillo
    "#FF7043",  # Caluroso  — naranja
    "#B71C1C",  # Muy cal.  — rojo oscuro
]


# ══════════════════════════════════════════════════════════════════
#  1. Funciones de membresía de las 6 entradas (grid 2×3)
# ══════════════════════════════════════════════════════════════════

def plot_membership_functions(
    var_defs: dict,
    highlight_inputs: dict | None = None,
) -> plt.Figure:
    """
    Grid 2×3 con las funciones de membresía de las 6 variables de entrada.
    Si se pasan highlight_inputs, se marca el valor actual con línea vertical.
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    axes = axes.flatten()

    for ax_idx, var_name in enumerate(INPUT_VARS):
        ax   = axes[ax_idx]
        vdef = var_defs[var_name]
        lo, hi = vdef["range"]
        x = np.linspace(lo, hi, 500)

        for ci, (set_name, (mf_type, params)) in enumerate(vdef["sets"].items()):
            y = evaluate_mf_array(x, mf_type, params)
            c = _COLORS[ci % len(_COLORS)]
            ax.plot(x, y, color=c, linewidth=2, label=set_name)
            ax.fill_between(x, y, alpha=0.07, color=c)

        if highlight_inputs and var_name in highlight_inputs:
            val = highlight_inputs[var_name]
            ax.axvline(val, color="black", linewidth=1.5,
                       linestyle="--", alpha=0.85, label=f"Valor: {val}")
            ax.text(val, 1.02, f"{val}", ha="center", va="bottom",
                    fontsize=8, color="black",
                    transform=ax.get_xaxis_transform())

        ax.set_title(f"{vdef['label']}", fontsize=9, fontweight="bold")
        ax.set_xlabel(vdef["units"])
        ax.set_ylabel("μ")
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.05, 1.18)
        ax.legend(fontsize=7, loc="upper right", framealpha=0.7,
                  ncol=1 if len(vdef["sets"]) <= 4 else 2)
        ax.grid(True, alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Funciones de Membresía — Variables de Entrada (ISO 7730:2005)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


# ══════════════════════════════════════════════════════════════════
#  2. Funciones de membresía de la salida PMV (Mamdani)
# ══════════════════════════════════════════════════════════════════

def plot_output_membership(
    var_defs:     dict,
    pmv_mamdani:  float | None = None,
    pmv_sugeno:   float | None = None,
    pmv_analytic: float | None = None,
) -> plt.Figure:
    """
    Muestra los 7 conjuntos difusos de la variable de salida PMV.

    Si se proporcionan valores PMV calculados, dibuja líneas verticales
    indicando la categoría resultante de cada modelo.
    """
    fig, ax = plt.subplots(figsize=(12, 4.5))
    pmv_def = var_defs["pmv"]
    x = np.linspace(-3, 3, 600)

    for i, (set_name, (mf_type, params)) in enumerate(pmv_def["sets"].items()):
        y = evaluate_mf_array(x, mf_type, params)
        ax.plot(x, y, color=_COLORS[i % len(_COLORS)], linewidth=2, label=set_name)
        ax.fill_between(x, y, alpha=0.08, color=_COLORS[i % len(_COLORS)])

    # Zonas de confort ISO 7730 (Tabla A.1)
    ax.axvspan(-0.7,  0.7, alpha=0.04, color="yellow",    label="Cat. C (±0.7)")
    ax.axvspan(-0.5,  0.5, alpha=0.06, color="orange",    label="Cat. B (±0.5)")
    ax.axvspan(-0.2,  0.2, alpha=0.08, color="limegreen", label="Cat. A (±0.2)")

    def _pmv_label_short(v: float) -> str:
        if v <= -2.5: return "Muy frío"
        if v <= -1.5: return "Fresco"
        if v <= -0.5: return "Lig. fresco"
        if v <   0.5: return "Neutro"
        if v <   1.5: return "Lig. caluroso"
        if v <   2.5: return "Caluroso"
        return "Muy caluroso"

    def _iso_cat(v: float) -> str:
        if -0.2 < v < 0.2:  return "Cat. A"
        if -0.5 < v < 0.5:  return "Cat. B"
        if -0.7 < v < 0.7:  return "Cat. C"
        return "Fuera de cat."

    # Marcadores de resultados actuales  (matplotlib marker codes)
    _markers = [
        (pmv_mamdani,  "#E53935", "v",  "Mamdani"),
        (pmv_sugeno,   "#1565C0", "^",  "Sugeno"),
        (pmv_analytic, "#2E7D32", "D",  "ISO 7730"),
    ]
    y_offsets = [1.08, 0.94, 0.80]   # alturas de anotación (transform axes)
    for (val, col, marker, lbl), y_off in zip(_markers, y_offsets):
        if val is None:
            continue
        cat   = _iso_cat(val)
        label = _pmv_label_short(val)
        ax.axvline(val, color=col, linewidth=2.2, linestyle="--", zorder=5)
        ax.scatter([val], [0], color=col, zorder=6, s=90, marker=marker)
        ax.text(
            val, y_off,
            f"{lbl}: {val:+.3f}\n{label} ({cat})",
            ha="center", va="bottom", fontsize=7.5, color=col,
            fontweight="bold", transform=ax.get_xaxis_transform(),
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col, alpha=0.85),
        )

    ax.set_title("Variable de salida — PMV (Tabla 1, ISO 7730:2005)",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("PMV — Índice de Voto Medio Predicho")
    ax.set_ylabel("Membresía μ")
    ax.set_xlim(-3, 3)
    ax.set_ylim(-0.05, 1.35)
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_xticklabels(
        ["-3\nMuy frío", "-2\nFresco", "-1\nLig.fresco",
         "0\nNeutro", "+1\nLig.caluroso", "+2\nCaluroso", "+3\nMuy caluroso"],
        fontsize=8,
    )
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.85, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════
#  3. Resultado Mamdani — área agregada y centroide
# ══════════════════════════════════════════════════════════════════

def plot_mamdani_result(
    x_output:   np.ndarray,
    aggregated: np.ndarray,
    pmv_crisp:  float,
    pmv_label:  str,
    case_name:  str = "",
) -> plt.Figure:
    """Muestra el área de membresía agregada y el centroide defuzzificado."""
    fig, ax = plt.subplots(figsize=(9, 4))

    ax.fill_between(x_output, aggregated, alpha=0.35, color="#2196F3",
                    label="Área agregada (unión máxima)")
    ax.plot(x_output, aggregated, color="#1565C0", linewidth=1.5)
    ax.axvline(pmv_crisp, color="#E53935", linewidth=2.5,
               linestyle="--", label=f"Centroide (COG) = {pmv_crisp:.3f}")
    ax.scatter([pmv_crisp], [0], color="#E53935", zorder=5, s=80)

    # Zonas de confort ISO 7730 (Tabla A.1)
    ax.axvspan(-0.5, 0.5, alpha=0.08, color="green")
    ax.axvspan(-0.2, 0.2, alpha=0.08, color="limegreen")
    ax.text(0, 1.08, "Cat. A/B", ha="center", va="bottom",
            fontsize=7, color="darkgreen",
            transform=ax.get_xaxis_transform())

    title = f"Mamdani — PMV = {pmv_crisp:.3f}  ({pmv_label})"
    if case_name:
        title = f"{case_name}  |  {title}"
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("PMV")
    ax.set_ylabel("μ")
    ax.set_xlim(-3, 3)
    ax.set_ylim(-0.05, 1.18)
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════
#  4. Resultado Sugeno — barras ponderadas y termómetro PMV
# ══════════════════════════════════════════════════════════════════

def plot_sugeno_result(
    active_rules: list,
    pmv_crisp:    float,
    pmv_label:    str,
    pmv_names:    list,
    case_name:    str = "",
) -> plt.Figure:
    """Muestra las reglas activas de Sugeno y la media ponderada."""
    if not active_rules:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.text(0.5, 0.5, "Ninguna regla disparó", ha="center", va="center",
                transform=ax.transAxes, fontsize=12)
        return fig

    # Agrupar pesos por índice PMV (posición 6 en la tupla de 6 variables)
    pmv_weights: dict[int, float] = {}
    for rule, strength, _f_out in active_rules:
        pmv_idx = rule[6]   # ← índice PMV está en posición 6
        pmv_weights[pmv_idx] = pmv_weights.get(pmv_idx, 0.0) + strength

    total_w = sum(pmv_weights.values()) or 1.0
    sorted_keys = sorted(pmv_weights)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    # — Barras de peso por categoría —
    labels  = [pmv_names[k] for k in sorted_keys]
    weights = [pmv_weights[k] / total_w * 100 for k in sorted_keys]
    colors  = [_COLORS[k % len(_COLORS)] for k in sorted_keys]
    bars = ax1.barh(labels, weights, color=colors, edgecolor="white", height=0.6)
    ax1.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=8)
    ax1.set_xlabel("Peso relativo (%)")
    ax1.set_title("Contribución por categoría PMV", fontweight="bold")
    ax1.set_xlim(0, max(weights) * 1.25)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(True, alpha=0.3, axis="x")

    # — Escala PMV con aguja —
    pmv_vals = np.linspace(-3, 3, 400)
    ax2.plot(pmv_vals, np.zeros_like(pmv_vals),
             color="#e0e0e0", linewidth=8, solid_capstyle="round")
    zone_map = {
        (-3, -2): "#1565C0", (-2, -1): "#42A5F5",
        (-1,  0): "#80DEEA", (0,   1): "#A5D6A7",
        ( 1,  2): "#FFCC02", ( 2,  3): "#EF5350",
    }
    for (lo, hi), col in zone_map.items():
        ax2.axvspan(lo, hi, ymin=0.35, ymax=0.65, color=col, alpha=0.6)

    ax2.axvline(pmv_crisp, color="#B71C1C", linewidth=3, zorder=5)
    ax2.scatter([pmv_crisp], [0], color="#B71C1C", zorder=6, s=150, marker="v")
    ax2.text(pmv_crisp, 0.55, f"{pmv_crisp:.3f}\n{pmv_label}",
             ha="center", va="bottom", fontsize=9, color="#B71C1C",
             fontweight="bold", transform=ax2.get_xaxis_transform())
    ax2.set_xlim(-3.3, 3.3)
    ax2.set_ylim(-0.6, 0.6)
    ax2.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    ax2.set_xticklabels(
        ["Muy\nfrío", "Fresco", "Lig.\nfresco",
         "Neutro", "Lig.\ncaluroso", "Caluroso", "Muy\ncaluroso"],
        fontsize=7,
    )
    ax2.set_yticks([])
    ax2.set_title(f"Sugeno — PMV = {pmv_crisp:.3f}  ({pmv_label})",
                  fontweight="bold")
    ax2.spines[["top", "right", "left"]].set_visible(False)

    title = "Resultado Sugeno"
    if case_name:
        title = f"{case_name}  |  {title}"
    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════
#  5. Comparación Mamdani vs Sugeno (todos los casos)
# ══════════════════════════════════════════════════════════════════

def plot_comparison(
    test_cases:      list[dict],
    mamdani_results: list[dict],
    sugeno_results:  list[dict],
    analytic_pmvs:   list[float] | None = None,
) -> plt.Figure:
    """
    Gráfica de barras comparativa para N casos de prueba.
    Muestra PMV Mamdani, Sugeno y (opcionally) PMV analítico ISO 7730.
    """
    n = len(test_cases)
    x = np.arange(n)
    w = 0.26

    case_names = [c["nombre"].split(" — ")[-1] for c in test_cases]
    mam_vals   = [r["pmv_crisp"] for r in mamdani_results]
    sug_vals   = [r["pmv_crisp"] for r in sugeno_results]

    fig, ax = plt.subplots(figsize=(11, 5))

    b1 = ax.bar(x - w, mam_vals, width=w, label="Mamdani",
                color="#1E88E5", edgecolor="white", zorder=3)
    b2 = ax.bar(x,      sug_vals, width=w, label="Sugeno",
                color="#43A047", edgecolor="white", zorder=3)
    ax.bar_label(b1, fmt="%.2f", padding=3, fontsize=8, color="#1565C0")
    ax.bar_label(b2, fmt="%.2f", padding=3, fontsize=8, color="#2E7D32")

    if analytic_pmvs:
        b3 = ax.bar(x + w, analytic_pmvs, width=w,
                    label="PMV analítico (ISO 7730)",
                    color="#E53935", edgecolor="white", zorder=3, alpha=0.85)
        ax.bar_label(b3, fmt="%.2f", padding=3, fontsize=8, color="#B71C1C")

    # Zonas de confort ISO 7730 Tabla A.1
    ax.axhspan(-0.5,  0.5, alpha=0.10, color="orange", label="Cat. B (PMV ±0.5)")
    ax.axhspan(-0.2,  0.2, alpha=0.10, color="limegreen", label="Cat. A (PMV ±0.2)")
    ax.axhline(0, color="gray", linewidth=0.8, linestyle=":")

    ax.set_xticks(x)
    ax.set_xticklabels(case_names, fontsize=9)
    ax.set_ylabel("PMV (Índice de Voto Medio Predicho)")
    ax.set_ylim(-3.6, 3.6)
    ax.set_yticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_yticklabels(
        ["−3\nMuy frío", "−2\nFresco", "−1\nLig.fresco",
         "0\nNeutro", "+1\nLig.caluroso", "+2\nCaluroso", "+3\nMuy caluroso"],
        fontsize=7,
    )
    ax.set_title("Comparación Mamdani vs Sugeno vs PMV Analítico ISO 7730",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, framealpha=0.8, ncol=2)
    ax.grid(True, alpha=0.3, axis="y", zorder=0)
    ax.spines[["top", "right"]].set_visible(False)

    # Diferencias Mamdani↔Sugeno
    for i, (m, s) in enumerate(zip(mam_vals, sug_vals)):
        ax.text(x[i], min(m, s) - 0.35, f"Δ={abs(m-s):.2f}",
                ha="center", va="top", fontsize=7, color="#5D4037")

    fig.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════
#  6. Membresías de entradas (barras horizontales por variable)
# ══════════════════════════════════════════════════════════════════

def plot_input_memberships(memberships: dict, var_defs: dict) -> plt.Figure:
    """Barras horizontales de membresía activa para cada una de las 6 entradas."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 5))
    axes = axes.flatten()

    for ax_idx, var_name in enumerate(INPUT_VARS):
        ax     = axes[ax_idx]
        sets   = list(memberships[var_name].keys())
        values = list(memberships[var_name].values())
        colors = [_COLORS[i % len(_COLORS)] for i in range(len(sets))]

        bars = ax.barh(sets, values, color=colors, edgecolor="white", height=0.55)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        ax.set_xlim(0, 1.18)
        ax.set_title(var_defs[var_name]["label"], fontsize=8, fontweight="bold")
        ax.set_xlabel("μ", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(True, alpha=0.3, axis="x")
        ax.tick_params(labelsize=7)

    fig.suptitle("Grados de Membresía — Entradas Actuales",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════
#  7. Resumen visual de un caso (membresías + Mamdani + Sugeno)
# ══════════════════════════════════════════════════════════════════

def plot_case_summary(
    case:       dict,
    mam_result: dict,
    sug_result: dict,
    var_defs:   dict,
) -> plt.Figure:
    """Vista compacta 3×3: 6 membresías de entrada + Mamdani + Sugeno."""
    fig = plt.figure(figsize=(16, 9))
    gs  = GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.35)

    # Posiciones para 6 variables de entrada (2 columnas × 3 filas)
    positions = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]

    for (row, col), var_name in zip(positions, INPUT_VARS):
        ax   = fig.add_subplot(gs[row, col])
        vdef = var_defs[var_name]
        lo, hi = vdef["range"]
        x = np.linspace(lo, hi, 400)

        for ci, (set_name, (mf_type, params)) in enumerate(vdef["sets"].items()):
            y = evaluate_mf_array(x, mf_type, params)
            c = _COLORS[ci % len(_COLORS)]
            ax.plot(x, y, color=c, linewidth=1.5, label=set_name)
            ax.fill_between(x, y, alpha=0.07, color=c)

        val = case["inputs"][var_name]
        ax.axvline(val, color="black", linewidth=1.5, linestyle="--")
        ax.set_title(f"{vdef['label']}\n{val} {vdef['units']}", fontsize=7.5)
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.05, 1.18)
        ax.legend(fontsize=5.5, loc="upper right", framealpha=0.7)
        ax.grid(True, alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)

    # — Resultado Mamdani —
    ax_mam = fig.add_subplot(gs[0:2, 2])
    x_out  = mam_result["x_output"]
    agg    = mam_result["aggregated"]
    pmv_m  = mam_result["pmv_crisp"]

    ax_mam.fill_between(x_out, agg, alpha=0.35, color="#2196F3")
    ax_mam.plot(x_out, agg, color="#1565C0", linewidth=1.2)
    ax_mam.axvline(pmv_m, color="#E53935", linewidth=2, linestyle="--")
    ax_mam.axvspan(-0.5, 0.5, alpha=0.07, color="green")
    ax_mam.set_title(
        f"Mamdani\nPMV = {pmv_m:.3f}  ({mam_result['pmv_label']})",
        fontsize=9, fontweight="bold",
    )
    ax_mam.set_xlim(-3, 3)
    ax_mam.set_ylim(-0.05, 1.1)
    ax_mam.set_xlabel("PMV", fontsize=8)
    ax_mam.set_ylabel("μ", fontsize=8)
    ax_mam.grid(True, alpha=0.3)
    ax_mam.spines[["top", "right"]].set_visible(False)

    # — Resultado Sugeno —
    ax_sug = fig.add_subplot(gs[2, 2])
    pmv_s  = sug_result["pmv_crisp"]
    pmv_names = ["Muy frío", "Fresco", "Lig. fresco", "Neutro",
                 "Lig. caluroso", "Caluroso", "Muy caluroso"]

    pmv_w: dict[int, float] = {}
    for rule, strength, _f_out in sug_result["active_rules"]:
        k = rule[6]   # ← posición 6 = pmv_idx
        pmv_w[k] = pmv_w.get(k, 0.0) + strength
    tot = sum(pmv_w.values()) or 1.0

    lbs  = [pmv_names[k] for k in sorted(pmv_w)]
    wts  = [pmv_w[k] / tot for k in sorted(pmv_w)]
    clrs = [_COLORS[k % len(_COLORS)] for k in sorted(pmv_w)]
    bars = ax_sug.barh(lbs, wts, color=clrs, edgecolor="white", height=0.5)
    ax_sug.bar_label(bars, fmt="%.3f", padding=3, fontsize=7)
    ax_sug.set_xlim(0, 1.2)
    ax_sug.set_title(
        f"Sugeno\nPMV = {pmv_s:.3f}  ({sug_result['pmv_label']})",
        fontsize=9, fontweight="bold",
    )
    ax_sug.set_xlabel("Peso relativo", fontsize=8)
    ax_sug.grid(True, alpha=0.3, axis="x")
    ax_sug.spines[["top", "right"]].set_visible(False)
    ax_sug.tick_params(labelsize=7)

    fig.suptitle(
        f"Caso: {case['nombre']}  |  {case['descripcion'][:80]}",
        fontsize=10, fontweight="bold",
    )
    return fig


# ══════════════════════════════════════════════════════════════════
#  8. Comparación difuso vs PMV analítico (scatter)
# ══════════════════════════════════════════════════════════════════

def plot_fuzzy_vs_analytic(
    analytic_pmvs: list[float],
    mamdani_pmvs:  list[float],
    sugeno_pmvs:   list[float],
    case_names:    list[str],
) -> plt.Figure:
    """Gráfica de dispersión: PMV difuso vs PMV analítico ISO 7730."""
    fig, ax = plt.subplots(figsize=(8, 5))

    x_ref = np.linspace(-3, 3, 100)
    ax.plot(x_ref, x_ref, "k--", linewidth=1, alpha=0.5, label="Referencia (y=x)")

    ax.scatter(analytic_pmvs, mamdani_pmvs, s=80, color="#1E88E5",
               zorder=5, label="Mamdani")
    ax.scatter(analytic_pmvs, sugeno_pmvs,  s=80, color="#43A047",
               marker="^", zorder=5, label="Sugeno")

    for i, name in enumerate(case_names):
        short = name.split(" — ")[-1][:12]
        ax.annotate(short, (analytic_pmvs[i], mamdani_pmvs[i]),
                    textcoords="offset points", xytext=(5, 5), fontsize=7)

    # Zonas de confort
    ax.axhspan(-0.5, 0.5, alpha=0.06, color="orange")
    ax.axvspan(-0.5, 0.5, alpha=0.06, color="orange")

    ax.set_xlabel("PMV Analítico ISO 7730 (Fanger)")
    ax.set_ylabel("PMV Difuso")
    ax.set_title("Validación: PMV difuso vs PMV analítico ISO 7730",
                 fontweight="bold")
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(-3.5, 3.5)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
