"""
membership_funcs.py
-------------------
Funciones de membresía y definición de variables para el sistema de confort
térmico.  Todos los rangos y variables están alineados con ISO 7730:2005 §4.1.

Variables de entrada (6 parámetros fundamentales de la norma):
  ta  — Temperatura del aire          10–35 °C    5 conjuntos
  tr  — Temperatura radiante media    10–40 °C    5 conjuntos
  hr  — Humedad relativa              20–80 %     4 conjuntos
  v   — Velocidad relativa del aire    0–1.0 m/s  4 conjuntos
  met — Tasa metabólica               0.8–4.0 MET 5 conjuntos
  clo — Aislamiento de la ropa         0–2.0 clo  4 conjuntos

Variable de salida Mamdani:
  pmv — Confort térmico (PMV)         -3 a +3     7 conjuntos
        Etiquetas conforme a Tabla 1 de ISO 7730:2005

Combinaciones de funciones de membresía disponibles:
  'trimf_trap'  → triangular (intermedios) + trapezoidal (extremos)
  'gauss_trap'  → gaussiana  (intermedios) + trapezoidal (extremos)
"""

from __future__ import annotations

import numpy as np


# ══════════════════════════════════════════════════════════════════
#  Funciones de membresía escalares (un punto)
# ══════════════════════════════════════════════════════════════════

def trimf_point(x: float, a: float, b: float, c: float) -> float:
    """Función de membresía triangular evaluada en un punto escalar."""
    left  = (x - a) / (b - a) if b != a else (1.0 if x >= a else 0.0)
    right = (c - x) / (c - b) if c != b else (1.0 if x <= c else 0.0)
    return float(max(0.0, min(left, right)))


def trapmf_point(x: float, a: float, b: float, c: float, d: float) -> float:
    """Función de membresía trapezoidal evaluada en un punto escalar."""
    if x < a or x > d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return (x - a) / (b - a) if b != a else 1.0
    return (d - x) / (d - c) if d != c else 1.0


def gaussmf_point(x: float, mean: float, sigma: float) -> float:
    """Función de membresía gaussiana evaluada en un punto escalar."""
    return float(np.exp(-0.5 * ((x - mean) / sigma) ** 2))


# ══════════════════════════════════════════════════════════════════
#  Funciones de membresía vectoriales (array NumPy)
# ══════════════════════════════════════════════════════════════════

def trimf_array(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    left  = np.where(b != a, (x - a) / (b - a), 1.0)
    right = np.where(c != b, (c - x) / (c - b), 1.0)
    return np.maximum(0.0, np.minimum(left, right))


def trapmf_array(x: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    result = np.zeros_like(x, dtype=float)
    result[(x >= a) & (x < b)]  = ((x[(x >= a) & (x < b)] - a) / (b - a)
                                    if b != a else 1.0)
    result[(x >= b) & (x <= c)] = 1.0
    result[(x > c) & (x <= d)]  = ((d - x[(x > c) & (x <= d)]) / (d - c)
                                    if d != c else 1.0)
    return result


def gaussmf_array(x: np.ndarray, mean: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - mean) / sigma) ** 2)


# ══════════════════════════════════════════════════════════════════
#  Evaluadores genéricos
# ══════════════════════════════════════════════════════════════════

def evaluate_mf_point(x: float, mf_type: str, params: list) -> float:
    """Evalúa cualquier función de membresía en un punto escalar."""
    if mf_type == "trimf":   return trimf_point(x, *params)
    if mf_type == "trapmf":  return trapmf_point(x, *params)
    if mf_type == "gaussmf": return gaussmf_point(x, *params)
    raise ValueError(f"Tipo de MF desconocido: '{mf_type}'")


def evaluate_mf_array(x: np.ndarray, mf_type: str, params: list) -> np.ndarray:
    """Evalúa cualquier función de membresía sobre un array NumPy."""
    if mf_type == "trimf":   return trimf_array(x, *params)
    if mf_type == "trapmf":  return trapmf_array(x, *params)
    if mf_type == "gaussmf": return gaussmf_array(x, *params)
    raise ValueError(f"Tipo de MF desconocido: '{mf_type}'")


# ══════════════════════════════════════════════════════════════════
#  Definición de las 6 variables de entrada + salida PMV
# ══════════════════════════════════════════════════════════════════

def get_variable_defs(mf_type: str = "trimf_trap") -> dict:
    """
    Retorna el diccionario completo de variables del sistema.

    Parámetro
    ---------
    mf_type : 'trimf_trap'  → triangular (intermedios) + trapezoidal (extremos)
              'gauss_trap'  → gaussiana  (intermedios) + trapezoidal (extremos)

    Estructura de cada variable
    ---------------------------
    {
        'range'  : (min, max),
        'units'  : str,
        'label'  : str,
        'iso_ref': referencia de la norma ISO 7730,
        'sets'   : dict  nombre → (mf_type_str, [params])
    }
    """

    # ── ta : Temperatura del aire  (ISO 7730 §4.1  tₐ : 10–30 °C) ──────────
    # Rango extendido a 35 °C para cubrir climas cálidos; la norma es válida
    # hasta 30 °C, los valores entre 30–35 °C se procesan con advertencia.
    if mf_type == "trimf_trap":
        ta_sets = {
            "Muy fría":  ("trapmf", [10, 10, 13, 16]),
            "Fría":      ("trimf",  [14, 17, 21]),
            "Neutra":    ("trimf",  [18, 23, 28]),
            "Cálida":    ("trimf",  [25, 28, 32]),
            "Caliente":  ("trapmf", [29, 33, 35, 35]),
        }
    else:
        ta_sets = {
            "Muy fría":  ("trapmf",  [10, 10, 13, 16]),
            "Fría":      ("gaussmf", [17.0, 1.8]),
            "Neutra":    ("gaussmf", [23.0, 2.5]),
            "Cálida":    ("gaussmf", [28.0, 2.0]),
            "Caliente":  ("trapmf",  [29, 33, 35, 35]),
        }

    # ── tr : Temperatura radiante media  (ISO 7730 §4.1  tᵣ : 10–40 °C) ────
    if mf_type == "trimf_trap":
        tr_sets = {
            "Muy fría":  ("trapmf", [10, 10, 13, 16]),
            "Fría":      ("trimf",  [14, 17, 21]),
            "Neutra":    ("trimf",  [18, 23, 28]),
            "Cálida":    ("trimf",  [25, 30, 35]),
            "Caliente":  ("trapmf", [33, 37, 40, 40]),
        }
    else:
        tr_sets = {
            "Muy fría":  ("trapmf",  [10, 10, 13, 16]),
            "Fría":      ("gaussmf", [17.0, 1.8]),
            "Neutra":    ("gaussmf", [23.0, 2.5]),
            "Cálida":    ("gaussmf", [30.0, 2.5]),
            "Caliente":  ("trapmf",  [33, 37, 40, 40]),
        }

    # ── hr : Humedad relativa  (proxy de pₐ;  nota §4.1 ISO 7730) ───────────
    # La norma usa la presión de vapor pₐ (Pa). A temperaturas moderadas, la HR
    # tiene influencia pequeña sobre el PMV (véase Anexo F, ISO 7730).
    if mf_type == "trimf_trap":
        hr_sets = {
            "Seca":        ("trapmf", [20, 20, 25, 35]),
            "Confortable": ("trimf",  [30, 50, 65]),
            "Húmeda":      ("trimf",  [55, 65, 75]),
            "Muy húmeda":  ("trapmf", [70, 77, 80, 80]),
        }
    else:
        hr_sets = {
            "Seca":        ("trapmf",  [20, 20, 25, 35]),
            "Confortable": ("gaussmf", [50.0, 8.0]),
            "Húmeda":      ("gaussmf", [65.0, 5.0]),
            "Muy húmeda":  ("trapmf",  [70, 77, 80, 80]),
        }

    # ── v : Velocidad relativa del aire  (ISO 7730 §4.1  vₐᵣ : 0–1 m/s) ────
    if mf_type == "trimf_trap":
        v_sets = {
            "Calma":    ("trapmf", [0.00, 0.00, 0.05, 0.15]),
            "Ligera":   ("trimf",  [0.10, 0.25, 0.45]),
            "Moderada": ("trimf",  [0.35, 0.55, 0.75]),
            "Alta":     ("trapmf", [0.65, 0.80, 1.00, 1.00]),
        }
    else:
        v_sets = {
            "Calma":    ("trapmf",  [0.00, 0.00, 0.05, 0.15]),
            "Ligera":   ("gaussmf", [0.25, 0.07]),
            "Moderada": ("gaussmf", [0.55, 0.08]),
            "Alta":     ("trapmf",  [0.65, 0.80, 1.00, 1.00]),
        }

    # ── met : Tasa metabólica  (ISO 7730 §4.1 + Tabla B.1;  M : 0.8–4 MET) ─
    if mf_type == "trimf_trap":
        met_sets = {
            "Reposo":     ("trapmf", [0.8, 0.8, 0.9, 1.1]),
            "Sedentario": ("trimf",  [0.9, 1.2, 1.5]),
            "Ligero":     ("trimf",  [1.3, 1.8, 2.3]),
            "Moderado":   ("trimf",  [2.1, 2.6, 3.2]),
            "Intenso":    ("trapmf", [2.8, 3.5, 4.0, 4.0]),
        }
    else:
        met_sets = {
            "Reposo":     ("trapmf",  [0.8, 0.8, 0.9, 1.1]),
            "Sedentario": ("gaussmf", [1.2, 0.15]),
            "Ligero":     ("gaussmf", [1.8, 0.25]),
            "Moderado":   ("gaussmf", [2.6, 0.30]),
            "Intenso":    ("trapmf",  [2.8, 3.5, 4.0, 4.0]),
        }

    # ── clo : Aislamiento de la ropa  (ISO 7730 §4.1 + Tabla C.1;  0–2 clo) ─
    if mf_type == "trimf_trap":
        clo_sets = {
            "Muy ligera": ("trapmf", [0.0, 0.0, 0.2, 0.5]),
            "Ligera":     ("trimf",  [0.3, 0.6, 1.0]),
            "Normal":     ("trimf",  [0.8, 1.1, 1.4]),
            "Abrigada":   ("trapmf", [1.2, 1.6, 2.0, 2.0]),
        }
    else:
        clo_sets = {
            "Muy ligera": ("trapmf",  [0.0, 0.0, 0.2, 0.5]),
            "Ligera":     ("gaussmf", [0.6, 0.15]),
            "Normal":     ("gaussmf", [1.1, 0.15]),
            "Abrigada":   ("trapmf",  [1.2, 1.6, 2.0, 2.0]),
        }

    # ── pmv : Salida Mamdani  (Tabla 1, ISO 7730:2005) ──────────────────────
    # Etiquetas corregidas respecto al original para coincidir con la norma.
    # Los conjuntos intermedios usan trimf siempre (independiente de mf_type)
    # para garantizar reproducibilidad del centroide.
    pmv_sets = {
        "Muy frío":      ("trapmf", [-3.0, -3.0, -2.5, -2.0]),
        "Fresco":        ("trimf",  [-2.5, -2.0, -1.0]),
        "Lig. fresco":   ("trimf",  [-2.0, -1.0,  0.0]),
        "Neutro":        ("trimf",  [-0.5,  0.0,  0.5]),
        "Lig. caluroso": ("trimf",  [ 0.0,  1.0,  2.0]),
        "Caluroso":      ("trimf",  [ 1.0,  2.0,  3.0]),
        "Muy caluroso":  ("trapmf", [ 2.0,  2.5,  3.0,  3.0]),
    }

    return {
        "ta": {
            "range":   (10, 35),
            "units":   "°C",
            "label":   "Temperatura del aire (tₐ)",
            "iso_ref": "ISO 7730 §4.1 — tₐ : 10–30 °C (válido); 30–35 °C con advertencia",
            "sets":    ta_sets,
        },
        "tr": {
            "range":   (10, 40),
            "units":   "°C",
            "label":   "Temperatura radiante media (tᵣ)",
            "iso_ref": "ISO 7730 §4.1 — tᵣ : 10–40 °C",
            "sets":    tr_sets,
        },
        "hr": {
            "range":   (20, 80),
            "units":   "%",
            "label":   "Humedad relativa (HR)",
            "iso_ref": "ISO 7730 §4.1 — proxy de pₐ; pequeña influencia §Anexo F",
            "sets":    hr_sets,
        },
        "v": {
            "range":   (0.0, 1.0),
            "units":   "m/s",
            "label":   "Velocidad relativa del aire (vₐᵣ)",
            "iso_ref": "ISO 7730 §4.1 — vₐᵣ : 0–1 m/s",
            "sets":    v_sets,
        },
        "met": {
            "range":   (0.8, 4.0),
            "units":   "MET",
            "label":   "Tasa metabólica (M)",
            "iso_ref": "ISO 7730 §4.1 + Tabla B.1 — M : 0.8–4 MET (46–232 W/m²)",
            "sets":    met_sets,
        },
        "clo": {
            "range":   (0.0, 2.0),
            "units":   "clo",
            "label":   "Aislamiento de la ropa (Iₗₗ)",
            "iso_ref": "ISO 7730 §4.1 + Tabla C.1 — Iₗₗ : 0–2 clo (0–0.31 m²K/W)",
            "sets":    clo_sets,
        },
        "pmv": {
            "range":   (-3.0, 3.0),
            "units":   "PMV",
            "label":   "Confort térmico (PMV)",
            "iso_ref": "ISO 7730 Tabla 1 — escala de 7 niveles de sensación térmica",
            "sets":    pmv_sets,
        },
    }


# ══════════════════════════════════════════════════════════════════
#  Fuzzificación
# ══════════════════════════════════════════════════════════════════

#: Variables de entrada del sistema (en orden canónico)
INPUT_VARS = ("ta", "tr", "hr", "v", "met", "clo")


def fuzzify(inputs: dict, var_defs: dict) -> dict:
    """
    Fuzzificación: calcula el grado de membresía de cada entrada
    en cada conjunto difuso de su variable.

    inputs   : {'ta': 22.0, 'tr': 22.0, 'hr': 50.0,
                'v': 0.1,   'met': 1.2,  'clo': 1.0}

    Retorna  : {'ta': {'Muy fría': 0.0, 'Neutra': 0.8, ...}, 'tr': {...}, ...}
    """
    result: dict[str, dict[str, float]] = {}
    for var in INPUT_VARS:
        x = inputs[var]
        result[var] = {
            name: evaluate_mf_point(x, mf_t, params)
            for name, (mf_t, params) in var_defs[var]["sets"].items()
        }
    return result
