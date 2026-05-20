"""
mamdani.py
----------
Motor de inferencia difusa tipo Mamdani para confort térmico (6 variables).

Proceso completo (ISO 7730 §4.1 como dominio del fenómeno):
  1. Fuzzificación   — grado de membresía de cada entrada
  2. Evaluación      — fuerza de disparo de cada regla  (AND = mínimo)
  3. Implicación     — recorte de la MF de salida al nivel de disparo
  4. Agregación      — unión máxima de todos los recortes
  5. Defuzzificación — centroide (COG) del área agregada
"""

from __future__ import annotations

import numpy as np
from membership_funcs import fuzzify, evaluate_mf_array, INPUT_VARS

_OUTPUT_RESOLUTION = 500   # puntos en el universo de salida PMV


def _build_output_universe() -> np.ndarray:
    return np.linspace(-3.0, 3.0, _OUTPUT_RESOLUTION)


# ══════════════════════════════════════════════════════════════════
#  Motor Mamdani principal
# ══════════════════════════════════════════════════════════════════

def mamdani_inference(
    inputs:   dict,
    rules:    list[tuple],
    var_defs: dict,
) -> dict:
    """
    Ejecuta la inferencia Mamdani completa.

    Parámetros
    ----------
    inputs   : {'ta': float, 'tr': float, 'hr': float,
                'v': float, 'met': float, 'clo': float}
    rules    : lista de tuplas (ta_i, tr_i, hr_i, v_i, met_i, clo_i, pmv_idx)
    var_defs : diccionario de definición de variables (get_variable_defs)

    Retorna
    -------
    {
      'pmv_crisp'        : float    — valor defuzzificado
      'pmv_label'        : str      — etiqueta lingüística ISO 7730
      'aggregated'       : ndarray  — MF agregada (para graficar)
      'x_output'         : ndarray  — universo de salida [-3, +3]
      'memberships'      : dict     — grados de membresía de entradas
      'firing_strengths' : list     — fuerza de disparo por regla
      'active_rules'     : list     — (regla, fuerza) con fuerza > 0
      'n_active'         : int      — número de reglas activas
    }
    """
    x_out = _build_output_universe()

    # ── 1. Fuzzificación ───────────────────────────────────────────
    memberships = fuzzify(inputs, var_defs)

    # Precargar listas de nombres por variable (orden = índice de regla)
    var_set_names = {
        var: list(var_defs[var]["sets"].keys())
        for var in INPUT_VARS
    }
    pmv_names = list(var_defs["pmv"]["sets"].keys())

    # ── 2-4. Evaluación + Implicación + Agregación ─────────────────
    aggregated       = np.zeros_like(x_out)
    firing_strengths = []
    active_rules     = []

    for rule in rules:
        ta_i, tr_i, hr_i, v_i, met_i, clo_i, pmv_idx = rule

        # Grados de membresía de cada antecedente
        mu_ta  = memberships["ta"] [var_set_names["ta"] [ta_i]]
        mu_tr  = memberships["tr"] [var_set_names["tr"] [tr_i]]
        mu_hr  = memberships["hr"] [var_set_names["hr"] [hr_i]]
        mu_v   = memberships["v"]  [var_set_names["v"]  [v_i]]
        mu_met = memberships["met"][var_set_names["met"][met_i]]
        mu_clo = memberships["clo"][var_set_names["clo"][clo_i]]

        # AND difuso = mínimo (operador estándar)
        strength = min(mu_ta, mu_tr, mu_hr, mu_v, mu_met, mu_clo)
        firing_strengths.append(strength)

        if strength > 1e-9:
            active_rules.append((rule, strength))

            # Implicación por mínimo (recorte)
            mf_type, mf_params = var_defs["pmv"]["sets"][pmv_names[pmv_idx]]
            pmv_mf  = evaluate_mf_array(x_out, mf_type, mf_params)
            clipped = np.minimum(pmv_mf, strength)

            # Agregación por máximo
            aggregated = np.maximum(aggregated, clipped)

    # ── 5. Defuzzificación — centroide (COG) ───────────────────────
    pmv_crisp = _defuzzify_centroid(x_out, aggregated)

    return {
        "pmv_crisp":         pmv_crisp,
        "pmv_label":         _pmv_label(pmv_crisp),
        "aggregated":        aggregated,
        "x_output":          x_out,
        "memberships":       memberships,
        "firing_strengths":  firing_strengths,
        "active_rules":      active_rules,
        "n_active":          len(active_rules),
    }


# ══════════════════════════════════════════════════════════════════
#  Defuzzificación — centroide (Center of Gravity)
# ══════════════════════════════════════════════════════════════════

def _defuzzify_centroid(x: np.ndarray, mf: np.ndarray) -> float:
    """
    Centroide del área:  x* = Σ(x · μ(x)) / Σ(μ(x))
    Si el área es cero (ninguna regla disparó) retorna 0.0.
    """
    denom = np.sum(mf)
    return float(np.sum(x * mf) / denom) if denom > 1e-12 else 0.0


# ══════════════════════════════════════════════════════════════════
#  Etiqueta lingüística PMV  (Tabla 1, ISO 7730:2005)
# ══════════════════════════════════════════════════════════════════

def _pmv_label(pmv: float) -> str:
    if pmv <= -2.5: return "Muy frío"
    if pmv <= -1.5: return "Fresco"
    if pmv <= -0.5: return "Lig. fresco"
    if pmv <   0.5: return "Neutro"
    if pmv <   1.5: return "Lig. caluroso"
    if pmv <   2.5: return "Caluroso"
    return "Muy caluroso"


def pmv_label(pmv: float) -> str:
    """API pública — etiqueta lingüística para un valor PMV numérico."""
    return _pmv_label(pmv)


# ══════════════════════════════════════════════════════════════════
#  Resumen de membresías (para tabla en Streamlit)
# ══════════════════════════════════════════════════════════════════

_VAR_LABELS = {
    "ta":  "Temp. aire (tₐ)",
    "tr":  "Temp. radiante (tᵣ)",
    "hr":  "Humedad (HR)",
    "v":   "Velocidad (v)",
    "met": "Actividad (M)",
    "clo": "Vestimenta (clo)",
}


def get_membership_summary(memberships: dict) -> list[dict]:
    """Convierte el dict de membresías en filas para st.dataframe."""
    rows = []
    for var, sets in memberships.items():
        for set_name, mu in sets.items():
            if mu > 1e-4:
                rows.append({
                    "Variable":      _VAR_LABELS.get(var, var),
                    "Conjunto":      set_name,
                    "Membresía (μ)": round(mu, 4),
                })
    return rows
