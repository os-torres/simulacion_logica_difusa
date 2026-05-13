"""
rules.py
--------
Base de reglas para el sistema de confort térmico.

Índices de variables:
  Temperatura : 0=Frío  1=Fresco  2=Neutro  3=Cálido  4=Caluroso
  Humedad     : 0=Seca  1=Confortable  2=Húmeda  3=Muy húmeda
  Velocidad   : 0=Calma  1=Suave  2=Moderada  3=Alta
  Actividad   : 0=Sedentaria  1=Ligera  2=Moderada  3=Intensa

  PMV salida  : 0=Muy frío  1=Frío  2=Lig.frío  3=Neutro
                4=Lig.cálido  5=Cálido  6=Muy cálido

Cada regla es una tupla: (temp_idx, hum_idx, vel_idx, act_idx, pmv_idx)
"""

import numpy as np

# ── Contribuciones al índice PMV (basadas en física térmica ISO 7730) ──────────
_TEMP_CONTRIB = [-2.0, -1.0,  0.0,  1.0,  2.0]   # Frío … Caluroso
_HUM_CONTRIB  = [-0.3,  0.0,  0.4,  0.8]           # Seca … Muy húmeda
_VEL_CONTRIB  = [ 0.0, -0.3, -0.7, -1.2]           # Calma … Alta (enfriamiento)
_ACT_CONTRIB  = [ 0.0,  0.5,  1.2,  2.5]           # Sedentaria … Intensa


def _score_to_pmv_idx(score: float) -> int:
    """Convierte un puntaje continuo de carga térmica a índice PMV [0-6]."""
    score = max(-3.0, min(3.0, score))          # clamp a rango PMV
    idx   = round((score + 3.0) / 6.0 * 6.0)  # mapear a [0, 6]
    return int(max(0, min(6, idx)))


# ─────────────────────────────────────────────
#  320 reglas completas  (5×4×4×4)
# ─────────────────────────────────────────────

def generate_all_rules() -> list[tuple]:
    """
    Genera las 320 reglas posibles (5 temp × 4 hum × 4 vel × 4 act).
    El consecuente PMV se determina por la carga térmica acumulada.
    """
    rules = []
    for t in range(5):
        for h in range(4):
            for v in range(4):
                for a in range(4):
                    score = (
                        _TEMP_CONTRIB[t]
                        + _HUM_CONTRIB[h]
                        + _VEL_CONTRIB[v]
                        + _ACT_CONTRIB[a]
                    )
                    pmv_idx = _score_to_pmv_idx(score)
                    rules.append((t, h, v, a, pmv_idx))
    return rules


# ─────────────────────────────────────────────
#  Subconjunto representativo (~40 reglas)
# ─────────────────────────────────────────────
#  Cubre los escenarios más importantes y pedagógicamente útiles.

_SUBSET_RULES = [
    # ── Condiciones de frío extremo ────────────────────────────────────
    (0, 0, 3, 0, 0),   # Frío, Seca, Alta vel, Sedentario → Muy frío
    (0, 0, 2, 0, 0),   # Frío, Seca, Moderada, Sedentario → Muy frío
    (0, 1, 1, 0, 1),   # Frío, Confort, Suave, Sedentario → Frío
    (0, 1, 0, 1, 1),   # Frío, Confort, Calma, Ligera     → Frío
    (0, 2, 0, 2, 2),   # Frío, Húmeda, Calma, Moderada    → Lig. frío
    (0, 3, 0, 3, 2),   # Frío, Muy húm, Calma, Intensa    → Lig. frío

    # ── Condiciones frescas ────────────────────────────────────────────
    (1, 0, 2, 0, 1),   # Fresco, Seca, Moderada, Sedent. → Frío
    (1, 0, 1, 0, 2),   # Fresco, Seca, Suave, Sedent.    → Lig. frío
    (1, 1, 0, 0, 2),   # Fresco, Confort, Calma, Sedent. → Lig. frío
    (1, 1, 1, 1, 2),   # Fresco, Confort, Suave, Ligera  → Lig. frío
    (1, 2, 0, 2, 3),   # Fresco, Húmeda, Calma, Moderada → Neutro
    (1, 3, 0, 3, 3),   # Fresco, Muy húm, Calma, Intensa → Neutro

    # ── Zona de confort neutro ─────────────────────────────────────────
    (2, 1, 0, 0, 3),   # Neutro, Confort, Calma, Sedent. → Neutro   ★
    (2, 1, 1, 0, 3),   # Neutro, Confort, Suave, Sedent. → Neutro
    (2, 0, 1, 1, 3),   # Neutro, Seca, Suave, Ligera     → Neutro
    (2, 1, 1, 1, 3),   # Neutro, Confort, Suave, Ligera  → Neutro
    (2, 2, 1, 0, 3),   # Neutro, Húmeda, Suave, Sedent.  → Neutro
    (2, 1, 2, 2, 3),   # Neutro, Confort, Moderada, Mod. → Neutro
    (2, 3, 2, 3, 4),   # Neutro, Muy húm, Moderada, Int. → Lig. cálido

    # ── Condiciones cálidas ────────────────────────────────────────────
    (3, 1, 0, 0, 4),   # Cálido, Confort, Calma, Sedent. → Lig. cálido ★
    (3, 2, 0, 0, 4),   # Cálido, Húmeda, Calma, Sedent.  → Lig. cálido
    (3, 2, 1, 1, 4),   # Cálido, Húmeda, Suave, Ligera   → Lig. cálido
    (3, 3, 0, 1, 5),   # Cálido, Muy húm, Calma, Ligera  → Cálido
    (3, 3, 0, 2, 5),   # Cálido, Muy húm, Calma, Moderada→ Cálido
    (3, 2, 0, 3, 5),   # Cálido, Húmeda, Calma, Intensa  → Cálido
    (3, 0, 2, 0, 3),   # Cálido, Seca, Moderada, Sedent. → Neutro

    # ── Condiciones calurosas ──────────────────────────────────────────
    (4, 1, 0, 0, 5),   # Caluroso, Confort, Calma, Sed.  → Cálido
    (4, 2, 0, 0, 5),   # Caluroso, Húmeda, Calma, Sed.   → Cálido
    (4, 3, 0, 0, 6),   # Caluroso, Muy húm, Calma, Sed.  → Muy cálido ★
    (4, 3, 0, 1, 6),   # Caluroso, Muy húm, Calma, Lig.  → Muy cálido
    (4, 2, 0, 2, 6),   # Caluroso, Húmeda, Calma, Mod.   → Muy cálido
    (4, 1, 0, 3, 6),   # Caluroso, Confort, Calma, Int.  → Muy cálido
    (4, 0, 2, 0, 4),   # Caluroso, Seca, Moderada, Sed.  → Lig. cálido
    (4, 0, 3, 0, 3),   # Caluroso, Seca, Alta, Sedent.   → Neutro

    # ── Efecto de la velocidad (enfriamiento) ──────────────────────────
    (3, 2, 3, 0, 3),   # Cálido, Húmeda, Alta, Sedent.   → Neutro
    (4, 1, 3, 0, 4),   # Caluroso, Confort, Alta, Sedent. → Lig. cálido
    (2, 0, 3, 3, 3),   # Neutro, Seca, Alta, Intensa      → Neutro
    (1, 0, 3, 3, 2),   # Fresco, Seca, Alta, Intensa      → Lig. frío
    (0, 0, 3, 3, 1),   # Frío, Seca, Alta, Intensa        → Frío
]


def get_subset_rules() -> list[tuple]:
    """Retorna el subconjunto de ~40 reglas representativas."""
    return list(_SUBSET_RULES)


# ─────────────────────────────────────────────
#  Conversión a texto legible
# ─────────────────────────────────────────────

_TEMP_NAMES = ['Frío', 'Fresco', 'Neutro', 'Cálido', 'Caluroso']
_HUM_NAMES  = ['Seca', 'Confortable', 'Húmeda', 'Muy húmeda']
_VEL_NAMES  = ['Calma', 'Suave', 'Moderada', 'Alta']
_ACT_NAMES  = ['Sedentaria', 'Ligera', 'Moderada', 'Intensa']
_PMV_NAMES  = ['Muy frío', 'Frío', 'Lig. frío', 'Neutro',
               'Lig. cálido', 'Cálido', 'Muy cálido']


def rule_to_text(rule: tuple) -> str:
    """Convierte una regla tupla a una cadena legible."""
    t, h, v, a, pmv = rule
    return (
        f"SI Temp es {_TEMP_NAMES[t]} "
        f"Y Hum es {_HUM_NAMES[h]} "
        f"Y Vel es {_VEL_NAMES[v]} "
        f"Y Act es {_ACT_NAMES[a]} "
        f"→ PMV es {_PMV_NAMES[pmv]}"
    )


def get_rule_names() -> dict:
    """Retorna los diccionarios de nombres para cada variable."""
    return {
        'temperatura': _TEMP_NAMES,
        'humedad':     _HUM_NAMES,
        'velocidad':   _VEL_NAMES,
        'actividad':   _ACT_NAMES,
        'pmv':         _PMV_NAMES,
    }


def parse_custom_rules(rules_text: str) -> tuple[list, list]:
    """
    Parsea reglas personalizadas ingresadas por el usuario en formato texto.

    Formato esperado (una regla por línea):
      t_idx, h_idx, v_idx, a_idx, pmv_idx
      Ejemplo:  2, 1, 0, 0, 3

    Retorna: (reglas_válidas, errores)
    """
    valid_rules = []
    errors      = []
    for i, line in enumerate(rules_text.strip().split('\n'), 1):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        try:
            parts = [int(p.strip()) for p in line.split(',')]
            if len(parts) != 5:
                errors.append(f"Línea {i}: se esperaban 5 valores, se encontraron {len(parts)}")
                continue
            t, h, v, a, pmv = parts
            if not (0 <= t <= 4):
                errors.append(f"Línea {i}: índice temperatura {t} fuera de rango [0-4]")
                continue
            if not (0 <= h <= 3):
                errors.append(f"Línea {i}: índice humedad {h} fuera de rango [0-3]")
                continue
            if not (0 <= v <= 3):
                errors.append(f"Línea {i}: índice velocidad {v} fuera de rango [0-3]")
                continue
            if not (0 <= a <= 3):
                errors.append(f"Línea {i}: índice actividad {a} fuera de rango [0-3]")
                continue
            if not (0 <= pmv <= 6):
                errors.append(f"Línea {i}: índice PMV {pmv} fuera de rango [0-6]")
                continue
            valid_rules.append((t, h, v, a, pmv))
        except ValueError:
            errors.append(f"Línea {i}: formato inválido → '{line}'")
    return valid_rules, errors


def custom_rules_template() -> str:
    """Retorna un texto de ejemplo para la entrada de reglas personalizadas."""
    lines = [
        "# Reglas personalizadas — formato: temp, hum, vel, act, pmv",
        "# Temperatura : 0=Frío  1=Fresco  2=Neutro  3=Cálido  4=Caluroso",
        "# Humedad     : 0=Seca  1=Confortable  2=Húmeda  3=Muy húmeda",
        "# Velocidad   : 0=Calma  1=Suave  2=Moderada  3=Alta",
        "# Actividad   : 0=Sedentaria  1=Ligera  2=Moderada  3=Intensa",
        "# PMV salida  : 0=Muy frío … 3=Neutro … 6=Muy cálido",
        "#",
        "# Ejemplo:",
        "2, 1, 0, 0, 3",   # Neutro, Confort, Calma, Sedentario → Neutro
        "3, 2, 0, 1, 4",   # Cálido, Húmeda, Calma, Ligera → Lig. cálido
        "0, 0, 2, 0, 0",   # Frío, Seca, Moderada, Sedentario → Muy frío
    ]
    return '\n'.join(lines)
