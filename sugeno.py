"""
sugeno.py
---------
Motor de inferencia difusa tipo Sugeno para confort térmico.

Proceso:
  1. Fuzzificación   — igual que Mamdani
  2. Evaluación      — fuerza de disparo (AND = mínimo)
  3. Consecuente     — constante OR función lineal por categoría PMV
  4. Defuzzificación — media ponderada: y* = Σ(wᵢ·fᵢ) / Σ(wᵢ)

Modos de salida:
  'constant' → cada regla produce la constante PMV del nivel correspondiente
               Constantes: {0:−3, 1:−2, 2:−1, 3:0, 4:1, 5:2, 6:3}

  'linear'   → cada categoría PMV tiene su propia función lineal en las
               entradas normalizadas, centrada en la constante del nivel.
               f_k(x) = c_k + Δ(x)
               donde Δ(x) = 0.30·T_n + 0.10·H_n − 0.20·V_n + 0.40·A_n
               con variables normalizadas a [0, 1].
               Las funciones capturan la sensibilidad local de cada variable.
"""

import numpy as np
from membership_funcs import fuzzify

# ── Constantes de salida por nivel PMV ────────────────────────────────────────
_PMV_CONSTANTS: dict[int, float] = {
    0: -3.0,   # Muy frío
    1: -2.0,   # Frío
    2: -1.0,   # Lig. frío
    3:  0.0,   # Neutro
    4:  1.0,   # Lig. cálido
    5:  2.0,   # Cálido
    6:  3.0,   # Muy cálido
}

# ── Rangos para normalización ─────────────────────────────────────────────────
_RANGES = {
    'temperatura': (10.0, 40.0),
    'humedad':     (20.0, 80.0),
    'velocidad':   (0.0,  1.5),
    'actividad':   (1.0,  4.0),
}


def _normalize(inputs: dict) -> dict:
    """Normaliza entradas al rango [0, 1]."""
    normed = {}
    for var, (lo, hi) in _RANGES.items():
        normed[var] = (inputs[var] - lo) / (hi - lo)
    return normed


def _linear_adjustment(normed: dict) -> float:
    """
    Ajuste local continuo basado en las entradas normalizadas.
    Coeficientes extraídos de la física del PMV (ISO 7730):
      +0.30 × T_n  — temperatura sube el calor percibido
      +0.10 × H_n  — humedad amplifica la sensación cálida
      −0.20 × V_n  — velocidad enfría (efecto convectivo)
      +0.40 × A_n  — actividad genera calor metabólico
    El ajuste se centra en 0 para no desplazar la constante base.
    """
    T_n = normed['temperatura']
    H_n = normed['humedad']
    V_n = normed['velocidad']
    A_n = normed['actividad']
    return (
          0.30 * (T_n - 0.50)
        + 0.10 * (H_n - 0.50)
        - 0.20 *  V_n
        + 0.40 * (A_n - 0.25)
    )


def _rule_output(pmv_idx: int, normed: dict, sugeno_type: str) -> float:
    """Calcula el consecuente de una regla según el tipo de Sugeno."""
    base = _PMV_CONSTANTS[pmv_idx]
    if sugeno_type == 'constant':
        return base
    # linear: constante de nivel + ajuste local (clamp a [-3, 3])
    return float(np.clip(base + _linear_adjustment(normed), -3.0, 3.0))


# ─────────────────────────────────────────────
#  Motor Sugeno principal
# ─────────────────────────────────────────────

def sugeno_inference(
    inputs:      dict,
    rules:       list,
    var_defs:    dict,
    sugeno_type: str = 'constant',
) -> dict:
    """
    Ejecuta la inferencia Sugeno completa.

    Parámetros
    ----------
    inputs      : {'temperatura': float, 'humedad': float,
                   'velocidad': float, 'actividad': float}
    rules       : lista de tuplas (t_idx, h_idx, v_idx, a_idx, pmv_idx)
    var_defs    : diccionario de definición de variables
    sugeno_type : 'constant' | 'linear'

    Retorna
    -------
    {
      'pmv_crisp'        : float  — PMV defuzzificado
      'pmv_label'        : str    — etiqueta lingüística
      'memberships'      : dict   — grados de membresía
      'firing_strengths' : list   — fuerza de disparo por regla
      'rule_outputs'     : list   — consecuente de cada regla
      'active_rules'     : list   — reglas con disparo > 0
      'weighted_outputs' : list   — w·f por regla activa
      'sugeno_type'      : str    — tipo usado
    }
    """
    # 1. Fuzzificación
    memberships = fuzzify(inputs, var_defs)
    normed      = _normalize(inputs)

    t_names = list(var_defs['temperatura']['sets'].keys())
    h_names = list(var_defs['humedad']['sets'].keys())
    v_names = list(var_defs['velocidad']['sets'].keys())
    a_names = list(var_defs['actividad']['sets'].keys())

    firing_strengths = []
    rule_outputs     = []
    active_rules     = []
    weighted_outputs = []

    numerator   = 0.0
    denominator = 0.0

    for rule in rules:
        t_idx, h_idx, v_idx, a_idx, pmv_idx = rule

        mu_t = memberships['temperatura'][t_names[t_idx]]
        mu_h = memberships['humedad'][h_names[h_idx]]
        mu_v = memberships['velocidad'][v_names[v_idx]]
        mu_a = memberships['actividad'][a_names[a_idx]]

        # AND = mínimo
        strength = min(mu_t, mu_h, mu_v, mu_a)
        firing_strengths.append(strength)

        f_out = _rule_output(pmv_idx, normed, sugeno_type)
        rule_outputs.append(f_out)

        if strength > 1e-9:
            active_rules.append((rule, strength, f_out))
            weighted_outputs.append(strength * f_out)
            numerator   += strength * f_out
            denominator += strength

    # Media ponderada
    if denominator > 1e-12:
        pmv_crisp = numerator / denominator
    else:
        pmv_crisp = 0.0

    pmv_crisp = float(np.clip(pmv_crisp, -3.0, 3.0))

    return {
        'pmv_crisp':         pmv_crisp,
        'pmv_label':         _pmv_label(pmv_crisp),
        'memberships':       memberships,
        'firing_strengths':  firing_strengths,
        'rule_outputs':      rule_outputs,
        'active_rules':      active_rules,
        'weighted_outputs':  weighted_outputs,
        'sugeno_type':       sugeno_type,
    }


# ─────────────────────────────────────────────
#  Función lineal explícita para mostrar al usuario
# ─────────────────────────────────────────────

def linear_formula_text() -> str:
    """Retorna la fórmula del ajuste lineal como texto LaTeX."""
    return (
        r"f_k(x) = c_k + 0.30 \cdot (T_n - 0.5)"
        r" + 0.10 \cdot (H_n - 0.5)"
        r" - 0.20 \cdot V_n"
        r" + 0.40 \cdot (A_n - 0.25)"
    )


def get_linear_params() -> dict:
    """Coeficientes del modelo lineal Sugeno."""
    return {
        'temperatura (T_n)':  '+0.30',
        'humedad (H_n)':      '+0.10',
        'velocidad (V_n)':    '−0.20',
        'actividad (A_n)':    '+0.40',
        'normalización':      'cada variable → [0, 1]',
    }


# ─────────────────────────────────────────────
#  Etiqueta lingüística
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
