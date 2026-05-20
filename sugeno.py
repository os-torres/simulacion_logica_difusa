"""
sugeno.py
---------
Motor de inferencia difusa tipo Sugeno para confort térmico (6 variables).

Proceso:
  1. Fuzzificación   — igual que Mamdani
  2. Evaluación      — fuerza de disparo  (AND = mínimo)
  3. Consecuente     — constante O función lineal por categoría PMV
  4. Defuzzificación — media ponderada:  y* = Σ(wᵢ · fᵢ) / Σ(wᵢ)

Modos de salida
---------------
'constant' : cada regla produce la constante PMV de su nivel.
             c_k ∈ {−3, −2, −1, 0, +1, +2, +3}

'linear'   : f_k(x) = c_k + Δ(x)
             donde Δ(x) es un ajuste lineal de las entradas normalizadas.
             Los coeficientes se derivan de las sensibilidades del PMV de
             Fanger (ISO 7730 §4.1) en la zona neutra, escaladas al rango
             de cada variable.  Véase _LINEAR_COEFFS.
"""

from __future__ import annotations

import numpy as np
from membership_funcs import fuzzify, INPUT_VARS

# ══════════════════════════════════════════════════════════════════
#  Constantes de salida por nivel PMV  (Sugeno de orden 0)
# ══════════════════════════════════════════════════════════════════

_PMV_CONSTANTS: dict[int, float] = {
    0: -3.0,   # Muy frío
    1: -2.0,   # Fresco
    2: -1.0,   # Lig. fresco
    3:  0.0,   # Neutro
    4: +1.0,   # Lig. caluroso
    5: +2.0,   # Caluroso
    6: +3.0,   # Muy caluroso
}

# ══════════════════════════════════════════════════════════════════
#  Coeficientes del modelo lineal  (Sugeno de orden 1)
# ══════════════════════════════════════════════════════════════════
#
# El ajuste Δ(x) se define como la variación del PMV respecto a las
# condiciones neutras de referencia, usando sensibilidades parciales
# derivadas del modelo de Fanger a punto de operación neutro:
#   tₐ=22°C, tᵣ=22°C, HR=50%, v=0.1 m/s, M=1.2 MET, clo=1.0 clo → PMV≈0
#
# Sensibilidades aproximadas (∂PMV/∂xᵢ) en el punto neutro:
#   ∂PMV/∂tₐ  ≈ +0.12  /°C   → sobre rango 25°C → contribución máx. ≈ +3.0
#   ∂PMV/∂tᵣ  ≈ +0.12  /°C   → sobre rango 30°C → contribución máx. ≈ +3.6
#   ∂PMV/∂HR  ≈ +0.006 /%    → sobre rango 60%  → contribución máx. ≈ +0.36
#   ∂PMV/∂v   ≈ −0.65  /(m/s)→ sobre rango  1 m/s→ contribución máx. ≈ −0.65
#   ∂PMV/∂M   ≈ +0.38  /MET  → sobre rango 3.2 MET→ contribución máx. ≈ +1.2
#   ∂PMV/∂clo ≈ +0.30  /clo  → sobre rango  2 clo → contribución máx. ≈ +0.60
#
# Los coeficientes se definen en desviación respecto al valor neutro de referencia
# para que el ajuste sea 0 en la condición neutra estándar.

_LINEAR_COEFFS: dict[str, float] = {
    "ta":  +0.12,   # °C — temperatura del aire
    "tr":  +0.12,   # °C — temperatura radiante
    "hr":  +0.006,  # %  — humedad relativa (efecto pequeño, Anexo F ISO 7730)
    "v":   -0.65,   # m/s — velocidad (enfriamiento convectivo)
    "met": +0.38,   # MET — tasa metabólica
    "clo": +0.30,   # clo — aislamiento de ropa
}

_LINEAR_REF: dict[str, float] = {
    "ta":   22.0,   # °C   — temperatura de referencia neutra
    "tr":   22.0,   # °C
    "hr":   50.0,   # %
    "v":     0.1,   # m/s
    "met":   1.2,   # MET
    "clo":   1.0,   # clo
}


def _linear_adjustment(inputs: dict) -> float:
    """
    Calcula el ajuste lineal Δ(x) = Σ cᵢ · (xᵢ − xᵢ_ref).
    Δ = 0 cuando las entradas son las condiciones neutras de referencia.
    """
    return sum(
        _LINEAR_COEFFS[var] * (inputs[var] - _LINEAR_REF[var])
        for var in INPUT_VARS
    )


def _rule_output(pmv_idx: int, inputs: dict, sugeno_type: str) -> float:
    """Consecuente de una regla según el tipo Sugeno elegido."""
    base = _PMV_CONSTANTS[pmv_idx]
    if sugeno_type == "constant":
        return base
    return float(np.clip(base + _linear_adjustment(inputs), -3.0, 3.0))


# ══════════════════════════════════════════════════════════════════
#  Motor Sugeno principal
# ══════════════════════════════════════════════════════════════════

def sugeno_inference(
    inputs:      dict,
    rules:       list[tuple],
    var_defs:    dict,
    sugeno_type: str = "constant",
) -> dict:
    """
    Ejecuta la inferencia Sugeno completa.

    Parámetros
    ----------
    inputs      : {'ta': float, 'tr': float, 'hr': float,
                   'v': float, 'met': float, 'clo': float}
    rules       : lista de tuplas (ta_i, tr_i, hr_i, v_i, met_i, clo_i, pmv_idx)
    var_defs    : diccionario de definición de variables
    sugeno_type : 'constant' | 'linear'

    Retorna
    -------
    {
      'pmv_crisp'        : float  — PMV por media ponderada
      'pmv_label'        : str    — etiqueta lingüística ISO 7730
      'memberships'      : dict   — grados de membresía de entradas
      'firing_strengths' : list   — fuerza de disparo por regla
      'rule_outputs'     : list   — consecuente de cada regla
      'active_rules'     : list   — (regla, fuerza, salida) con fuerza > 0
      'sugeno_type'      : str    — tipo usado
      'n_active'         : int    — número de reglas activas
    }
    """
    # ── 1. Fuzzificación ───────────────────────────────────────────
    memberships = fuzzify(inputs, var_defs)

    var_set_names = {
        var: list(var_defs[var]["sets"].keys())
        for var in INPUT_VARS
    }

    firing_strengths = []
    rule_outputs     = []
    active_rules     = []
    numerator        = 0.0
    denominator      = 0.0

    # ── 2. Evaluación de reglas ────────────────────────────────────
    for rule in rules:
        ta_i, tr_i, hr_i, v_i, met_i, clo_i, pmv_idx = rule

        mu_ta  = memberships["ta"] [var_set_names["ta"] [ta_i]]
        mu_tr  = memberships["tr"] [var_set_names["tr"] [tr_i]]
        mu_hr  = memberships["hr"] [var_set_names["hr"] [hr_i]]
        mu_v   = memberships["v"]  [var_set_names["v"]  [v_i]]
        mu_met = memberships["met"][var_set_names["met"][met_i]]
        mu_clo = memberships["clo"][var_set_names["clo"][clo_i]]

        strength = min(mu_ta, mu_tr, mu_hr, mu_v, mu_met, mu_clo)
        firing_strengths.append(strength)

        f_out = _rule_output(pmv_idx, inputs, sugeno_type)
        rule_outputs.append(f_out)

        if strength > 1e-9:
            active_rules.append((rule, strength, f_out))
            numerator   += strength * f_out
            denominator += strength

    # ── 3. Defuzzificación — media ponderada ───────────────────────
    pmv_crisp = (float(np.clip(numerator / denominator, -3.0, 3.0))
                 if denominator > 1e-12 else 0.0)

    return {
        "pmv_crisp":         pmv_crisp,
        "pmv_label":         _pmv_label(pmv_crisp),
        "memberships":       memberships,
        "firing_strengths":  firing_strengths,
        "rule_outputs":      rule_outputs,
        "active_rules":      active_rules,
        "sugeno_type":       sugeno_type,
        "n_active":          len(active_rules),
    }


# ══════════════════════════════════════════════════════════════════
#  Utilidades de inspección del modelo lineal
# ══════════════════════════════════════════════════════════════════

def linear_formula_text() -> str:
    """Fórmula del ajuste lineal en formato LaTeX."""
    return (
        r"f_k(x) = c_k "
        r"+ 0.12\,(t_a - 22) "
        r"+ 0.12\,(t_r - 22) "
        r"+ 0.006\,(HR - 50) "
        r"- 0.65\,(v - 0.1) "
        r"+ 0.38\,(M - 1.2) "
        r"+ 0.30\,(clo - 1.0)"
    )


def get_linear_params() -> dict:
    """Coeficientes y referencias del modelo lineal para mostrar al usuario."""
    return {
        "ta  [°C]  ": "+0.12  (sensibilidad ∂PMV/∂tₐ, ISO 7730)",
        "tr  [°C]  ": "+0.12  (sensibilidad ∂PMV/∂tᵣ, ISO 7730)",
        "HR  [%]   ": "+0.006 (pequeño efecto — Anexo F ISO 7730)",
        "v   [m/s] ": "−0.65  (enfriamiento convectivo ISO 7730 §6.2)",
        "M   [MET] ": "+0.38  (calor metabólico ISO 7730 Tabla B.1)",
        "clo [clo] ": "+0.30  (aislamiento térmico ISO 7730 Tabla C.1)",
        "Referencia neutra": "tₐ=22°C · tᵣ=22°C · HR=50% · v=0.1m/s · M=1.2MET · clo=1.0",
    }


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
