"""
plots.py
--------
Todas las visualizaciones matplotlib del sistema de confort térmico.
Cada función retorna un objeto Figure listo para st.pyplot().
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

from membership_funcs import evaluate_mf_array, get_variable_defs

matplotlib.rcParams.update({
    'font.family':  'DejaVu Sans',
    'font.size':    10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
})

# Paleta de colores por conjunto difuso (hasta 7 colores)
_COLORS = [
    '#2196F3', '#4CAF50', '#FF9800', '#E91E63',
    '#9C27B0', '#00BCD4', '#F44336',
]


# ─────────────────────────────────────────────
#  1. Funciones de membresía de entradas
# ─────────────────────────────────────────────

def plot_membership_functions(
    var_defs:        dict,
    highlight_inputs: dict | None = None,
) -> plt.Figure:
    """
    Muestra las funciones de membresía de las 4 variables de entrada
    en un grid 2×2. Si se pasan highlight_inputs, marca el valor actual
    con una línea vertical y anota los grados de membresía activos.
    """
    input_vars = ['temperatura', 'humedad', 'velocidad', 'actividad']
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    axes = axes.flatten()

    for ax_idx, var_name in enumerate(input_vars):
        ax   = axes[ax_idx]
        vdef = var_defs[var_name]
        lo, hi = vdef['range']
        x    = np.linspace(lo, hi, 500)

        for color_i, (set_name, (mf_type, params)) in enumerate(vdef['sets'].items()):
            y = evaluate_mf_array(x, mf_type, params)
            ax.plot(x, y, color=_COLORS[color_i % len(_COLORS)],
                    linewidth=2, label=set_name)
            ax.fill_between(x, y, alpha=0.08, color=_COLORS[color_i % len(_COLORS)])

        # Línea vertical del valor actual
        if highlight_inputs and var_name in highlight_inputs:
            val = highlight_inputs[var_name]
            ax.axvline(val, color='black', linewidth=1.5,
                       linestyle='--', alpha=0.8, label=f'Valor: {val}')
            # Anotación del valor
            ax.text(val, 1.02, f'{val}', ha='center', va='bottom',
                    fontsize=8, color='black',
                    transform=ax.get_xaxis_transform())

        ax.set_title(f'{vdef["label"]} ({vdef["units"]})')
        ax.set_xlabel(vdef['units'])
        ax.set_ylabel('Membresía μ')
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.05, 1.15)
        ax.legend(fontsize=8, loc='upper right', framealpha=0.7)
        ax.grid(True, alpha=0.3)
        ax.spines[['top', 'right']].set_visible(False)

    fig.suptitle('Funciones de Membresía — Variables de Entrada', fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


# ─────────────────────────────────────────────
#  2. Funciones de membresía de salida (PMV)
# ─────────────────────────────────────────────

def plot_output_membership(var_defs: dict) -> plt.Figure:
    """Muestra las 7 funciones de membresía de la salida PMV (Mamdani)."""
    fig, ax = plt.subplots(figsize=(10, 4))
    pmv_def = var_defs['pmv']
    x = np.linspace(-3, 3, 600)

    for i, (set_name, (mf_type, params)) in enumerate(pmv_def['sets'].items()):
        y = evaluate_mf_array(x, mf_type, params)
        ax.plot(x, y, color=_COLORS[i % len(_COLORS)], linewidth=2, label=set_name)
        ax.fill_between(x, y, alpha=0.08, color=_COLORS[i % len(_COLORS)])

    ax.set_title('Funciones de Membresía — Salida: Confort Térmico (PMV)', fontsize=12, fontweight='bold')
    ax.set_xlabel('PMV (Índice de Voto Medio Predicho)')
    ax.set_ylabel('Membresía μ')
    ax.set_xlim(-3, 3)
    ax.set_ylim(-0.05, 1.15)
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_xticklabels(['-3\nMuy frío', '-2\nFrío', '-1\nLig.frío',
                         '0\nNeutro', '+1\nLig.cálido', '+2\nCálido', '+3\nMuy cálido'],
                        fontsize=8)
    ax.legend(fontsize=9, loc='upper right', framealpha=0.8, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────
#  3. Resultado Mamdani — área agregada
# ─────────────────────────────────────────────

def plot_mamdani_result(
    x_output:   np.ndarray,
    aggregated: np.ndarray,
    pmv_crisp:  float,
    pmv_label:  str,
    case_name:  str = '',
) -> plt.Figure:
    """
    Muestra el área de membresía agregada y el centroide defuzzificado.
    """
    fig, ax = plt.subplots(figsize=(9, 4))

    ax.fill_between(x_output, aggregated, alpha=0.35, color='#2196F3', label='Área agregada')
    ax.plot(x_output, aggregated, color='#1565C0', linewidth=1.5)
    ax.axvline(pmv_crisp, color='#E53935', linewidth=2.5,
               linestyle='--', label=f'Centroide PMV = {pmv_crisp:.3f}')
    ax.scatter([pmv_crisp], [0], color='#E53935', zorder=5, s=80)

    # Zona de confort
    ax.axvspan(-0.5, 0.5, alpha=0.08, color='green')
    ax.text(0, 1.05, 'Zona confort', ha='center', va='bottom',
            fontsize=8, color='green', transform=ax.get_xaxis_transform())

    title = f'Mamdani — Resultado: {pmv_label} ({pmv_crisp:.3f})'
    if case_name:
        title = f'{case_name} | ' + title
    ax.set_title(title, fontweight='bold')
    ax.set_xlabel('PMV')
    ax.set_ylabel('Membresía μ')
    ax.set_xlim(-3, 3)
    ax.set_ylim(-0.05, 1.15)
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────
#  4. Resultado Sugeno — barras ponderadas
# ─────────────────────────────────────────────

def plot_sugeno_result(
    active_rules: list,
    pmv_crisp:    float,
    pmv_label:    str,
    pmv_names:    list,
    case_name:    str = '',
) -> plt.Figure:
    """
    Muestra las reglas activas de Sugeno como barras con su peso,
    y la media ponderada resultante.
    """
    if not active_rules:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.text(0.5, 0.5, 'Ninguna regla disparó', ha='center', va='center',
                transform=ax.transAxes, fontsize=12)
        return fig

    # Agrupar por índice PMV
    pmv_weights: dict[int, float] = {}
    for rule, strength, f_out in active_rules:
        pmv_idx = rule[4]
        pmv_weights[pmv_idx] = pmv_weights.get(pmv_idx, 0.0) + strength

    total_w = sum(pmv_weights.values())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    # — Barras de peso por categoría —
    labels  = [pmv_names[k] for k in sorted(pmv_weights)]
    weights = [pmv_weights[k] / total_w * 100 for k in sorted(pmv_weights)]
    colors  = [_COLORS[k % len(_COLORS)] for k in sorted(pmv_weights)]

    bars = ax1.barh(labels, weights, color=colors, edgecolor='white', height=0.6)
    ax1.bar_label(bars, fmt='%.1f%%', padding=4, fontsize=9)
    ax1.set_xlabel('Peso relativo (%)')
    ax1.set_title('Contribución por categoría PMV', fontweight='bold')
    ax1.set_xlim(0, max(weights) * 1.2)
    ax1.spines[['top', 'right']].set_visible(False)
    ax1.grid(True, alpha=0.3, axis='x')

    # — Escala PMV con aguja —
    pmv_vals = np.linspace(-3, 3, 400)
    ax2.plot(pmv_vals, np.zeros_like(pmv_vals), color='#e0e0e0', linewidth=8, solid_capstyle='round')

    # Colorear zonas
    zone_colors = {(-3, -2): '#1565C0', (-2, -1): '#42A5F5',
                   (-1, 0):  '#80DEEA', (0, 1):   '#A5D6A7',
                   (1, 2):   '#FFCC02', (2, 3):   '#EF5350'}
    for (lo, hi), col in zone_colors.items():
        ax2.axvspan(lo, hi, ymin=0.35, ymax=0.65, color=col, alpha=0.6)

    ax2.axvline(pmv_crisp, color='#B71C1C', linewidth=3, zorder=5)
    ax2.scatter([pmv_crisp], [0], color='#B71C1C', zorder=6, s=150, marker='v')
    ax2.text(pmv_crisp, 0.55, f'{pmv_crisp:.3f}\n{pmv_label}',
             ha='center', va='bottom', fontsize=10, color='#B71C1C', fontweight='bold',
             transform=ax2.get_xaxis_transform())

    ax2.set_xlim(-3.2, 3.2)
    ax2.set_ylim(-0.6, 0.6)
    ax2.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    ax2.set_xticklabels(['Muy\nfrío', 'Frío', 'Lig.\nfrío',
                          'Neutro', 'Lig.\ncálido', 'Cálido', 'Muy\ncálido'], fontsize=8)
    ax2.set_yticks([])
    ax2.set_title(f'Sugeno — PMV = {pmv_crisp:.3f}  ({pmv_label})', fontweight='bold')
    ax2.spines[['top', 'right', 'left']].set_visible(False)

    title = 'Resultado Sugeno'
    if case_name:
        title = f'{case_name} | ' + title
    fig.suptitle(title, fontsize=12, fontweight='bold')
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────
#  5. Comparación Mamdani vs Sugeno
# ─────────────────────────────────────────────

def plot_comparison(
    test_cases:      list[dict],
    mamdani_results: list[dict],
    sugeno_results:  list[dict],
) -> plt.Figure:
    """
    Gráfica de barras comparativa para los N casos de prueba.
    Muestra PMV Mamdani vs Sugeno lado a lado con zona de confort sombreada.
    """
    n = len(test_cases)
    case_names = [c['nombre'] for c in test_cases]
    mam_vals   = [r['pmv_crisp'] for r in mamdani_results]
    sug_vals   = [r['pmv_crisp'] for r in sugeno_results]

    x    = np.arange(n)
    w    = 0.32
    fig, ax = plt.subplots(figsize=(10, 5))

    b1 = ax.bar(x - w/2, mam_vals, width=w, label='Mamdani',
                color='#1E88E5', edgecolor='white', zorder=3)
    b2 = ax.bar(x + w/2, sug_vals, width=w, label='Sugeno',
                color='#43A047', edgecolor='white', zorder=3)

    ax.bar_label(b1, fmt='%.2f', padding=4, fontsize=9, color='#1565C0')
    ax.bar_label(b2, fmt='%.2f', padding=4, fontsize=9, color='#2E7D32')

    # Zona de confort
    ax.axhspan(-0.5, 0.5, alpha=0.12, color='orange',
               label='Zona confort (−0.5 a +0.5)')
    ax.axhline(0, color='gray', linewidth=0.8, linestyle=':')

    ax.set_xticks(x)
    ax.set_xticklabels(case_names, fontsize=10)
    ax.set_ylabel('PMV (Índice de Voto Medio Predicho)')
    ax.set_ylim(-3.5, 3.5)
    ax.set_yticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_yticklabels(['−3\nMuy frío', '−2\nFrío', '−1\nLig.frío',
                         '0\nNeutro', '+1\nLig.cálido', '+2\nCálido', '+3\nMuy cálido'],
                        fontsize=8)
    ax.set_title('Comparación Mamdani vs Sugeno — Casos de Prueba',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, framealpha=0.8)
    ax.grid(True, alpha=0.3, axis='y', zorder=0)
    ax.spines[['top', 'right']].set_visible(False)

    # Diferencia
    for i, (m, s) in enumerate(zip(mam_vals, sug_vals)):
        diff = abs(m - s)
        ax.text(x[i], min(m, s) - 0.3, f'Δ={diff:.2f}',
                ha='center', va='top', fontsize=8, color='#6D4C41')

    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────
#  6. Tabla de membresías de entrada (barras)
# ─────────────────────────────────────────────

def plot_input_memberships(memberships: dict, var_defs: dict) -> plt.Figure:
    """
    Muestra las membresías activas de cada variable de entrada
    como mini-barras horizontales.
    """
    input_vars = ['temperatura', 'humedad', 'velocidad', 'actividad']
    fig, axes  = plt.subplots(1, 4, figsize=(13, 3))

    for ax_idx, var_name in enumerate(input_vars):
        ax     = axes[ax_idx]
        sets   = list(memberships[var_name].keys())
        values = list(memberships[var_name].values())
        colors = [_COLORS[i % len(_COLORS)] for i in range(len(sets))]

        bars = ax.barh(sets, values, color=colors, edgecolor='white', height=0.5)
        ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=8)
        ax.set_xlim(0, 1.15)
        ax.set_title(var_defs[var_name]['label'], fontsize=9, fontweight='bold')
        ax.set_xlabel('μ', fontsize=9)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(True, alpha=0.3, axis='x')
        ax.tick_params(labelsize=8)

    fig.suptitle('Grados de Membresía — Valores de Entrada Actuales',
                 fontsize=11, fontweight='bold')
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────
#  7. Resumen visual de un caso completo
# ─────────────────────────────────────────────

def plot_case_summary(
    case:            dict,
    mam_result:      dict,
    sug_result:      dict,
    var_defs:        dict,
) -> plt.Figure:
    """
    Vista compacta para un caso: membresías + resultado Mamdani + resultado Sugeno.
    """
    fig = plt.figure(figsize=(14, 8))
    gs  = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    input_vars = ['temperatura', 'humedad', 'velocidad', 'actividad']
    positions  = [(0, 0), (0, 1), (1, 0), (1, 1)]

    # — Membresías de entrada —
    for (row, col), var_name in zip(positions, input_vars):
        ax   = fig.add_subplot(gs[row, col])
        vdef = var_defs[var_name]
        lo, hi = vdef['range']
        x    = np.linspace(lo, hi, 400)

        for ci, (set_name, (mf_type, params)) in enumerate(vdef['sets'].items()):
            y = evaluate_mf_array(x, mf_type, params)
            ax.plot(x, y, color=_COLORS[ci % len(_COLORS)], linewidth=1.5, label=set_name)
            ax.fill_between(x, y, alpha=0.07, color=_COLORS[ci % len(_COLORS)])

        val = case['inputs'][var_name]
        ax.axvline(val, color='black', linewidth=1.5, linestyle='--')
        ax.set_title(f'{vdef["label"]}\nValor: {val} {vdef["units"]}', fontsize=8)
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.05, 1.15)
        ax.legend(fontsize=6, loc='upper right', framealpha=0.7)
        ax.grid(True, alpha=0.25)
        ax.spines[['top', 'right']].set_visible(False)

    # — Resultado Mamdani —
    ax_mam = fig.add_subplot(gs[0, 2])
    x_out  = mam_result['x_output']
    agg    = mam_result['aggregated']
    pmv_m  = mam_result['pmv_crisp']

    ax_mam.fill_between(x_out, agg, alpha=0.35, color='#2196F3')
    ax_mam.plot(x_out, agg, color='#1565C0', linewidth=1.2)
    ax_mam.axvline(pmv_m, color='#E53935', linewidth=2, linestyle='--')
    ax_mam.set_title(f'Mamdani\nPMV = {pmv_m:.3f}  ({mam_result["pmv_label"]})',
                     fontsize=9, fontweight='bold')
    ax_mam.set_xlim(-3, 3)
    ax_mam.set_ylim(-0.05, 1.1)
    ax_mam.set_xlabel('PMV', fontsize=8)
    ax_mam.set_ylabel('μ', fontsize=8)
    ax_mam.grid(True, alpha=0.3)
    ax_mam.spines[['top', 'right']].set_visible(False)

    # — Resultado Sugeno —
    ax_sug = fig.add_subplot(gs[1, 2])
    pmv_s  = sug_result['pmv_crisp']
    pmv_names = ['Muy frío', 'Frío', 'Lig. frío', 'Neutro',
                 'Lig. cálido', 'Cálido', 'Muy cálido']

    # Agrupar pesos por categoría
    pmv_w: dict[int, float] = {}
    for rule, strength, f_out in sug_result['active_rules']:
        k = rule[4]
        pmv_w[k] = pmv_w.get(k, 0.0) + strength
    tot = sum(pmv_w.values()) or 1.0

    lbs = [pmv_names[k] for k in sorted(pmv_w)]
    wts = [pmv_w[k] / tot for k in sorted(pmv_w)]
    clr = [_COLORS[k % len(_COLORS)] for k in sorted(pmv_w)]
    bars = ax_sug.barh(lbs, wts, color=clr, edgecolor='white', height=0.5)
    ax_sug.bar_label(bars, fmt='%.3f', padding=3, fontsize=7)
    ax_sug.set_xlim(0, 1.2)
    ax_sug.set_title(f'Sugeno\nPMV = {pmv_s:.3f}  ({sug_result["pmv_label"]})',
                     fontsize=9, fontweight='bold')
    ax_sug.set_xlabel('Peso relativo', fontsize=8)
    ax_sug.grid(True, alpha=0.3, axis='x')
    ax_sug.spines[['top', 'right']].set_visible(False)
    ax_sug.tick_params(labelsize=7)

    fig.suptitle(f'Caso: {case["nombre"]}  |  {case["descripcion"]}',
                 fontsize=12, fontweight='bold')
    return fig
