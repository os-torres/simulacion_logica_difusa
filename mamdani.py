"""
mamdani.py
----------
Motor de inferencia difusa tipo Mamdani para confort térmico.

Proceso:
  1. Fuzzificación   — grado de membresía de cada entrada
  2. Evaluación      — fuerza de disparo de cada regla (AND = mín)
  3. Implicación     — recortar MF de salida al nivel de disparo
  4. Agregación      — unión (máximo) de todos los recortes
  5. Defuzzificación — centroide del área agregada
"""

import numpy as np
from membership_funcs import fuzzify, evaluate_mf_array

# Resolución del universo de salida (más puntos = más preciso)
_OUTPUT_RESOLUTION = 500


def _build_output_universe() -> np.ndarray:
    return np.linspace(-3.0, 3.0, _OUTPUT_RESOLUTION)


# ─────────────────────────────────────────────
#  Motor Mamdani principal
# ─────────────────────────────────────────────

def mamdani_inference(
    inputs:   dict,
    rules:    list,
    var_defs: dict,
) -> dict:
    """
    Ejecuta la inferencia Mamdani completa.

    Parámetros
    ----------
    inputs   : {'temperatura': float, 'humedad': float,
                'velocidad': float, 'actividad': float}
    rules    : lista de tuplas (t_idx, h_idx, v_idx, a_idx, pmv_idx)
    var_defs : diccionario de definición de variables (de get_variable_defs)

    Retorna
    -------
    {
      'pmv_crisp'        : float   — valor defuzzificado
      'pmv_label'        : str     — etiqueta lingüística
      'aggregated'       : ndarray — MF agregada (para graficar)
      'x_output'         : ndarray — universo de salida
      'memberships'      : dict    — grados de membresía de entradas
      'firing_strengths' : list    — fuerza de disparo por regla
      'active_rules'     : list    — reglas con disparo > 0
    }
    """
    x_out = _build_output_universe()

    # 1. Fuzzificación
    memberships = fuzzify(inputs, var_defs)

    # Nombres de conjuntos por variable (orden importa)
    t_names   = list(var_defs['temperatura']['sets'].keys())
    h_names   = list(var_defs['humedad']['sets'].keys())
    v_names   = list(var_defs['velocidad']['sets'].keys())
    a_names   = list(var_defs['actividad']['sets'].keys())
    pmv_names = list(var_defs['pmv']['sets'].keys())

    # 2. Evaluación de reglas + Implicación + Agregación
    aggregated      = np.zeros_like(x_out)
    firing_strengths = []
    active_rules     = []

    for rule in rules:
        t_idx, h_idx, v_idx, a_idx, pmv_idx = rule

        mu_t = memberships['temperatura'][t_names[t_idx]]
        mu_h = memberships['humedad'][h_names[h_idx]]
        mu_v = memberships['velocidad'][v_names[v_idx]]
        mu_a = memberships['actividad'][a_names[a_idx]]

        # AND = mínimo
        strength = min(mu_t, mu_h, mu_v, mu_a)
        firing_strengths.append(strength)

        if strength > 1e-9:
            active_rules.append((rule, strength))

            # MF de salida recortada (implicación por mínimo)
            pmv_mf_type, pmv_params = var_defs['pmv']['sets'][pmv_names[pmv_idx]]
            pmv_mf = evaluate_mf_array(x_out, pmv_mf_type, pmv_params)
            clipped = np.minimum(pmv_mf, strength)

            # Agregación = máximo
            aggregated = np.maximum(aggregated, clipped)

    # 3. Defuzzificación (centroide)
    pmv_crisp = _defuzzify_centroid(x_out, aggregated)

    return {
        'pmv_crisp':         pmv_crisp,
        'pmv_label':         _pmv_label(pmv_crisp),
        'aggregated':        aggregated,
        'x_output':          x_out,
        'memberships':       memberships,
        'firing_strengths':  firing_strengths,
        'active_rules':      active_rules,
    }


# ─────────────────────────────────────────────
#  Defuzzificación por centroide
# ─────────────────────────────────────────────

def _defuzzify_centroid(x: np.ndarray, mf: np.ndarray) -> float:
    """
    Centroide (Center of Gravity):
        x* = Σ(x · μ(x)) / Σ(μ(x))
    Si el área es 0 (ninguna regla dispara) retorna 0.
    """
    denom = np.sum(mf)
    if denom < 1e-12:
        return 0.0
    return float(np.sum(x * mf) / denom)


# ─────────────────────────────────────────────
#  Etiqueta lingüística del PMV
# ─────────────────────────────────────────────

def _pmv_label(pmv: float) -> str:
    if pmv <= -2.5:
        return 'Muy frío'
    if pmv <= -1.5:
        return 'Frío'
    if pmv <= -0.5:
        return 'Lig. frío'
    if pmv <   0.5:
        return 'Neutro'
    if pmv <   1.5:
        return 'Lig. cálido'
    if pmv <   2.5:
        return 'Cálido'
    return 'Muy cálido'


def pmv_label(pmv: float) -> str:
    """Exportable — etiqueta lingüística para un valor PMV."""
    return _pmv_label(pmv)


# ─────────────────────────────────────────────
#  Información de membresías de entrada
# ─────────────────────────────────────────────

def get_membership_summary(memberships: dict) -> list[dict]:
    """
    Convierte el dict de membresías en una lista de filas
    para mostrar en una tabla de Streamlit.
    """
    rows = []
    var_labels = {
        'temperatura': 'Temperatura',
        'humedad':     'Humedad',
        'velocidad':   'Velocidad',
        'actividad':   'Actividad',
    }
    for var, sets in memberships.items():
        for set_name, mu in sets.items():
            if mu > 1e-4:
                rows.append({
                    'Variable': var_labels.get(var, var),
                    'Conjunto': set_name,
                    'Membresía (μ)': round(mu, 4),
                })
    return rows
