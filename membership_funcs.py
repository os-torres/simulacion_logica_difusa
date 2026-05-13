"""
membership_funcs.py
-------------------
Funciones de membresía y definición de variables para el sistema
de confort térmico en edificaciones (ISO 7730 / Fanger PMV).

Variables de entrada:
  - Temperatura del aire  : 10–40 °C  | 5 conjuntos
  - Humedad relativa       : 20–80 %   | 4 conjuntos
  - Velocidad del aire     : 0–1.5 m/s | 4 conjuntos
  - Actividad metabólica   : 1–4 MET   | 4 conjuntos

Variable de salida (Mamdani):
  - Confort térmico (PMV)  : -3 a +3   | 7 conjuntos
"""

import numpy as np


# ─────────────────────────────────────────────
#  Funciones de membresía escalares (un punto)
# ─────────────────────────────────────────────

def trimf_point(x: float, a: float, b: float, c: float) -> float:
    """Membresía triangular en un punto escalar."""
    if b == a:
        left = 1.0 if x >= a else 0.0
    else:
        left = (x - a) / (b - a)
    if c == b:
        right = 1.0 if x <= c else 0.0
    else:
        right = (c - x) / (c - b)
    return float(max(0.0, min(left, right)))


def trapmf_point(x: float, a: float, b: float, c: float, d: float) -> float:
    """Membresía trapezoidal en un punto escalar.

    Bug fix: usar < a y > d (estricto) para que los bordes exactos
    a y d tengan membresía correcta cuando a==b o c==d (trapecios abiertos).
    Ejemplo: trapmf(10, [10,10,13,17]) debe retornar 1.0, no 0.0.
    """
    if x < a or x > d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return (x - a) / (b - a) if b != a else 1.0
    return (d - x) / (d - c) if d != c else 1.0


def gaussmf_point(x: float, mean: float, sigma: float) -> float:
    """Membresía gaussiana en un punto escalar."""
    return float(np.exp(-0.5 * ((x - mean) / sigma) ** 2))


# ─────────────────────────────────────────────
#  Funciones de membresía vectoriales (array)
# ─────────────────────────────────────────────

def trimf_array(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    left  = np.where(b != a, (x - a) / (b - a), 1.0)
    right = np.where(c != b, (c - x) / (c - b), 1.0)
    return np.maximum(0.0, np.minimum(left, right))


def trapmf_array(x: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    result = np.zeros_like(x, dtype=float)
    rise   = (x >= a) & (x < b)
    top    = (x >= b) & (x <= c)
    fall   = (x > c) & (x <= d)
    result[rise] = (x[rise] - a) / (b - a) if b != a else 1.0
    result[top]  = 1.0
    result[fall] = (d - x[fall]) / (d - c) if d != c else 1.0
    return result


def gaussmf_array(x: np.ndarray, mean: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - mean) / sigma) ** 2)


# ─────────────────────────────────────────────
#  Evaluador genérico
# ─────────────────────────────────────────────

def evaluate_mf_point(x: float, mf_type: str, params: list) -> float:
    """Evalúa cualquier función de membresía en un punto."""
    if mf_type == 'trimf':
        return trimf_point(x, *params)
    if mf_type == 'trapmf':
        return trapmf_point(x, *params)
    if mf_type == 'gaussmf':
        return gaussmf_point(x, *params)
    raise ValueError(f"Tipo de MF desconocido: {mf_type}")


def evaluate_mf_array(x: np.ndarray, mf_type: str, params: list) -> np.ndarray:
    """Evalúa cualquier función de membresía sobre un array."""
    if mf_type == 'trimf':
        return trimf_array(x, *params)
    if mf_type == 'trapmf':
        return trapmf_array(x, *params)
    if mf_type == 'gaussmf':
        return gaussmf_array(x, *params)
    raise ValueError(f"Tipo de MF desconocido: {mf_type}")


# ─────────────────────────────────────────────
#  Definición de variables
# ─────────────────────────────────────────────

def get_variable_defs(mf_type: str = 'trimf_trap') -> dict:
    """
    Retorna el diccionario completo de variables.

    mf_type:
      'trimf_trap'  → Triangular (intermedios) + Trapezoidal (extremos)
      'gauss_trap'  → Gaussiana  (intermedios) + Trapezoidal (extremos)

    Estructura de cada variable:
      {
        'range'  : (min, max),
        'units'  : str,
        'label'  : str,
        'sets'   : OrderedDict  nombre → (mf_type_str, [params])
      }
    """
    # ── Temperatura del aire ──────────────────────────────────────
    if mf_type == 'trimf_trap':
        temp_sets = {
            'Frío':     ('trapmf', [10, 10, 13, 17]),
            'Fresco':   ('trimf',  [15, 19, 23]),
            'Neutro':   ('trimf',  [21, 25, 29]),
            'Cálido':   ('trimf',  [27, 31, 35]),
            'Caluroso': ('trapmf', [33, 37, 40, 40]),
        }
    else:
        temp_sets = {
            'Frío':     ('trapmf',  [10, 10, 13, 17]),
            'Fresco':   ('gaussmf', [19, 2.0]),
            'Neutro':   ('gaussmf', [25, 2.0]),
            'Cálido':   ('gaussmf', [31, 2.0]),
            'Caluroso': ('trapmf',  [33, 37, 40, 40]),
        }

    # ── Humedad relativa ─────────────────────────────────────────
    if mf_type == 'trimf_trap':
        hum_sets = {
            'Seca':       ('trapmf', [20, 20, 25, 35]),
            'Confortable':('trimf',  [30, 45, 60]),
            'Húmeda':     ('trimf',  [55, 65, 75]),
            'Muy húmeda': ('trapmf', [70, 77, 80, 80]),
        }
    else:
        hum_sets = {
            'Seca':       ('trapmf',  [20, 20, 25, 35]),
            'Confortable':('gaussmf', [45, 8.0]),
            'Húmeda':     ('gaussmf', [65, 5.0]),
            'Muy húmeda': ('trapmf',  [70, 77, 80, 80]),
        }

    # ── Velocidad del aire ───────────────────────────────────────
    if mf_type == 'trimf_trap':
        vel_sets = {
            'Calma':    ('trapmf', [0.0,  0.0,  0.10, 0.25]),
            'Suave':    ('trimf',  [0.15, 0.40, 0.65]),
            'Moderada': ('trimf',  [0.50, 0.75, 1.00]),
            'Alta':     ('trapmf', [0.85, 1.10, 1.50, 1.50]),
        }
    else:
        vel_sets = {
            'Calma':    ('trapmf',  [0.0,  0.0,  0.10, 0.25]),
            'Suave':    ('gaussmf', [0.40, 0.10]),
            'Moderada': ('gaussmf', [0.75, 0.10]),
            'Alta':     ('trapmf',  [0.85, 1.10, 1.50, 1.50]),
        }

    # ── Actividad metabólica (MET) ───────────────────────────────
    if mf_type == 'trimf_trap':
        act_sets = {
            'Sedentaria': ('trapmf', [1.0, 1.0, 1.2, 1.6]),
            'Ligera':     ('trimf',  [1.4, 1.8, 2.2]),
            'Moderada':   ('trimf',  [2.0, 2.5, 3.0]),
            'Intensa':    ('trapmf', [2.8, 3.3, 4.0, 4.0]),
        }
    else:
        act_sets = {
            'Sedentaria': ('trapmf',  [1.0, 1.0, 1.2, 1.6]),
            'Ligera':     ('gaussmf', [1.8, 0.20]),
            'Moderada':   ('gaussmf', [2.5, 0.28]),
            'Intensa':    ('trapmf',  [2.8, 3.3, 4.0, 4.0]),
        }

    # ── PMV — salida (siempre trimf + trapmf; igual para ambos modos) ──
    pmv_sets = {
        'Muy frío':        ('trapmf', [-3.0, -3.0, -2.5, -2.0]),
        'Frío':            ('trimf',  [-2.5, -2.0, -1.0]),
        'Lig. frío':       ('trimf',  [-1.5, -1.0, -0.25]),
        'Neutro':          ('trimf',  [-0.75, 0.0,  0.75]),
        'Lig. cálido':     ('trimf',  [0.25,  1.0,  1.50]),
        'Cálido':          ('trimf',  [1.0,   2.0,  2.50]),
        'Muy cálido':      ('trapmf', [2.0,   2.5,  3.0,  3.0]),
    }

    return {
        'temperatura': {
            'range': (10, 40),
            'units': '°C',
            'label': 'Temperatura del aire',
            'sets':  temp_sets,
        },
        'humedad': {
            'range': (20, 80),
            'units': '%',
            'label': 'Humedad relativa',
            'sets':  hum_sets,
        },
        'velocidad': {
            'range': (0.0, 1.5),
            'units': 'm/s',
            'label': 'Velocidad del aire',
            'sets':  vel_sets,
        },
        'actividad': {
            'range': (1.0, 4.0),
            'units': 'MET',
            'label': 'Actividad metabólica',
            'sets':  act_sets,
        },
        'pmv': {
            'range': (-3.0, 3.0),
            'units': 'PMV',
            'label': 'Confort térmico (PMV)',
            'sets':  pmv_sets,
        },
    }


# ─────────────────────────────────────────────
#  Fuzzificación
# ─────────────────────────────────────────────

def fuzzify(inputs: dict, var_defs: dict) -> dict:
    """
    Calcula el grado de membresía de cada entrada en cada conjunto difuso.

    inputs:
      {'temperatura': 28.0, 'humedad': 65.0, 'velocidad': 0.1, 'actividad': 1.2}

    Retorna:
      {'temperatura': {'Frío': 0.0, 'Fresco': 0.0, 'Neutro': 0.0, ...}, ...}
    """
    result = {}
    for var_name in ['temperatura', 'humedad', 'velocidad', 'actividad']:
        x = inputs[var_name]
        result[var_name] = {}
        for set_name, (mf_t, params) in var_defs[var_name]['sets'].items():
            result[var_name][set_name] = evaluate_mf_point(x, mf_t, params)
    return result
