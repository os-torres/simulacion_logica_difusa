"""
rules.py
--------
Base de reglas del sistema de confort térmico para los 6 parámetros ISO 7730.

Formato de cada regla:
    (ta_i, tr_i, hr_i, v_i, met_i, clo_i, pmv_idx)

Índices de cada variable:
    ta  (temp. aire)    : 0=Muy fría  1=Fría  2=Neutra  3=Cálida   4=Caliente
    tr  (temp. rad.)    : 0=Muy fría  1=Fría  2=Neutra  3=Cálida   4=Caliente
    hr  (humedad)       : 0=Seca  1=Confortable  2=Húmeda  3=Muy húmeda
    v   (velocidad)     : 0=Calma  1=Ligera  2=Moderada  3=Alta
    met (metab.)        : 0=Reposo  1=Sedentario  2=Ligero  3=Moderado  4=Intenso
    clo (vestimenta)    : 0=Muy ligera  1=Ligera  2=Normal  3=Abrigada

    pmv_idx             : 0=Muy frío  1=Fresco  2=Lig. fresco  3=Neutro
                          4=Lig. caluroso  5=Caluroso  6=Muy caluroso

Generación de las 8 000 reglas completas
-----------------------------------------
Las reglas se obtienen evaluando la ecuación de Fanger (ISO 7730 §4.1) en el
punto medio de cada conjunto difuso, lo que garantiza:
  1. Coherencia física con la norma.
  2. Cobertura completa del espacio de entradas.
  3. Reproducibilidad y trazabilidad.
"""

from __future__ import annotations

from functools import lru_cache

from iso7730 import compute_pmv

# ══════════════════════════════════════════════════════════════════
#  Puntos representativos de cada conjunto  (pico o centroide)
# ══════════════════════════════════════════════════════════════════

#: Valores usados para evaluar la ecuación de Fanger al generar las reglas.
#: Corresponden al pico (triángulo) o al centro del plateau (trapecio).

_TA_MID  = [12.0, 17.0, 23.0, 28.0, 33.0]   # °C
_TR_MID  = [12.0, 17.0, 23.0, 30.0, 37.0]   # °C
_HR_MID  = [25.0, 50.0, 65.0, 77.0]          # %
_V_MID   = [0.05, 0.25, 0.55, 0.80]          # m/s
_MET_MID = [0.85, 1.20, 1.80, 2.60, 3.50]   # MET
_CLO_MID = [0.20, 0.60, 1.10, 1.60]          # clo

# ══════════════════════════════════════════════════════════════════
#  Etiquetas (para conversión texto ↔ índice)
# ══════════════════════════════════════════════════════════════════

TA_NAMES  = ["Muy fría", "Fría", "Neutra", "Cálida", "Caliente"]
TR_NAMES  = ["Muy fría", "Fría", "Neutra", "Cálida", "Caliente"]
HR_NAMES  = ["Seca", "Confortable", "Húmeda", "Muy húmeda"]
V_NAMES   = ["Calma", "Ligera", "Moderada", "Alta"]
MET_NAMES = ["Reposo", "Sedentario", "Ligero", "Moderado", "Intenso"]
CLO_NAMES = ["Muy ligera", "Ligera", "Normal", "Abrigada"]
PMV_NAMES = ["Muy frío", "Fresco", "Lig. fresco", "Neutro",
             "Lig. caluroso", "Caluroso", "Muy caluroso"]


# ══════════════════════════════════════════════════════════════════
#  Conversión PMV analítico → índice de categoría [0-6]
# ══════════════════════════════════════════════════════════════════

def pmv_to_idx(pmv: float) -> int:
    """
    Mapea el valor PMV continuo al índice de categoría lingüística [0–6].
    Los límites coinciden con los puntos de cruce de las funciones de membresía
    de salida definidas en membership_funcs.py.
    """
    if pmv <= -2.5: return 0   # Muy frío
    if pmv <= -1.5: return 1   # Fresco
    if pmv <= -0.5: return 2   # Lig. fresco
    if pmv <   0.5: return 3   # Neutro
    if pmv <   1.5: return 4   # Lig. caluroso
    if pmv <   2.5: return 5   # Caluroso
    return 6                   # Muy caluroso


# ══════════════════════════════════════════════════════════════════
#  Generación de las 8 000 reglas completas
# ══════════════════════════════════════════════════════════════════

@lru_cache(maxsize=1)
def generate_all_rules() -> list[tuple]:
    """
    Genera las 8 000 reglas posibles (5×5×4×4×5×4).

    El consecuente PMV se calcula con la ecuación de Fanger (ISO 7730 §4.1)
    evaluada en el punto representativo de cada conjunto difuso.

    Las reglas quedan cacheadas para evitar recálculo en cada ejecución.
    """
    rules: list[tuple] = []
    for ta_i, ta_v in enumerate(_TA_MID):
        for tr_i, tr_v in enumerate(_TR_MID):
            for hr_i, hr_v in enumerate(_HR_MID):
                for v_i, v_v in enumerate(_V_MID):
                    for met_i, met_v in enumerate(_MET_MID):
                        for clo_i, clo_v in enumerate(_CLO_MID):
                            pmv = compute_pmv(ta_v, tr_v, v_v, hr_v, met_v, clo_v)
                            rules.append(
                                (ta_i, tr_i, hr_i, v_i, met_i, clo_i,
                                 pmv_to_idx(pmv))
                            )
    return rules


# ══════════════════════════════════════════════════════════════════
#  Subconjunto representativo (~60 reglas)
# ══════════════════════════════════════════════════════════════════
# Diseñadas manualmente para cubrir todos los rangos PMV con escenarios
# físicamente significativos alineados con Tabla A.5 de ISO 7730:2005.
# Cada escenario tiene una justificación física documentada.
#
# Formato: (ta_i, tr_i, hr_i, v_i, met_i, clo_i, pmv_idx)

_SUBSET_RULES: list[tuple] = [
    # ── PMV = 0 : Muy frío ──────────────────────────────────────────────────
    # ta=Muy fría, tr=Muy fría, v=Alta, met=Sedentario, clo=Muy ligera → −3
    (0, 0, 0, 3, 1, 0, 0),
    # ta=Muy fría, tr=Muy fría, hr=Seca, v=Moderada, met=Reposo, clo=Ligera
    (0, 0, 0, 2, 0, 1, 0),
    # ta=Fría, tr=Muy fría, v=Alta, met=Reposo, clo=Ligera → −3
    (1, 0, 0, 3, 0, 1, 0),

    # ── PMV = 1 : Fresco ────────────────────────────────────────────────────
    # ta=Muy fría, hr=Confortable, v=Calma, met=Sedentario, clo=Normal → −2
    (0, 0, 1, 0, 1, 2, 1),
    # ta=Fría, tr=Fría, v=Ligera, met=Sedentario, clo=Ligera → −2
    (1, 1, 0, 1, 1, 1, 1),
    # ta=Fría, tr=Fría, v=Calma, met=Reposo, clo=Normal → −2
    (1, 1, 1, 0, 0, 2, 1),
    # ta=Muy fría, tr=Fría, v=Calma, met=Ligero, clo=Normal → −2
    (0, 1, 1, 0, 2, 2, 1),

    # ── PMV = 2 : Lig. fresco ───────────────────────────────────────────────
    # ta=Fría, tr=Fría, v=Calma, met=Sedentario, clo=Normal → −1
    (1, 1, 1, 0, 1, 2, 2),
    # ta=Neutra, tr=Fría, v=Moderada, met=Sedentario, clo=Ligera → −1
    (2, 1, 0, 2, 1, 1, 2),
    # ta=Fría, tr=Neutra, v=Calma, met=Ligero, clo=Normal → −1
    (1, 2, 1, 0, 2, 2, 2),
    # ta=Fría, tr=Fría, v=Calma, met=Moderado, clo=Ligera → −1
    (1, 1, 1, 0, 3, 1, 2),
    # ta=Muy fría, tr=Fría, v=Calma, met=Intenso, clo=Normal → −1
    (0, 1, 1, 0, 4, 2, 2),

    # ── PMV = 3 : Neutro (zona de confort óptima) ───────────────────────────
    # Referencia: Tabla A.5 ISO 7730 — Oficina despacho, invierno (22 °C, 1.0 clo)
    (2, 2, 1, 0, 1, 2, 3),
    # Referencia: Tabla A.5 ISO 7730 — Oficina despacho, verano (24.5 °C, 0.5 clo)
    (2, 2, 1, 0, 1, 1, 3),
    # ta=Neutra, tr=Neutra, v=Ligera, met=Sedentario, clo=Normal
    (2, 2, 1, 1, 1, 2, 3),
    # ta=Neutra, tr=Neutra, v=Ligera, met=Ligero, clo=Ligera
    (2, 2, 1, 1, 2, 1, 3),
    # ta=Fría, tr=Fría, met=Ligero, clo=Normal → neutro (actividad compensa)
    (1, 1, 1, 0, 2, 2, 3),
    # ta=Cálida, tr=Cálida, v=Alta, met=Sedentario, clo=Muy ligera → neutro
    (3, 3, 0, 3, 1, 0, 3),
    # ta=Neutra, tr=Cálida, v=Moderada, met=Sedentario, clo=Ligera → neutro
    (2, 3, 1, 2, 1, 1, 3),
    # ta=Cálida, tr=Neutra, v=Moderada, met=Sedentario, clo=Ligera → neutro
    (3, 2, 0, 2, 1, 1, 3),

    # ── PMV = 4 : Lig. caluroso ─────────────────────────────────────────────
    # ta=Cálida, tr=Cálida, v=Calma, met=Sedentario, clo=Ligera → +1
    (3, 3, 1, 0, 1, 1, 4),
    # ta=Cálida, tr=Neutra, v=Calma, met=Ligero, clo=Normal → +1
    (3, 2, 1, 0, 2, 2, 4),
    # ta=Neutra, tr=Cálida, v=Calma, met=Ligero, clo=Normal → +1
    (2, 3, 1, 0, 2, 2, 4),
    # ta=Neutra, tr=Neutra, v=Calma, met=Moderado, clo=Normal → +1
    (2, 2, 1, 0, 3, 2, 4),
    # ta=Cálida, tr=Cálida, hr=Húmeda, v=Calma, met=Sedentario → +1
    (3, 3, 2, 0, 1, 1, 4),

    # ── PMV = 5 : Caluroso ──────────────────────────────────────────────────
    # ta=Caliente, tr=Cálida, v=Calma, met=Sedentario, clo=Ligera → +2
    (4, 3, 1, 0, 1, 1, 5),
    # ta=Cálida, tr=Caliente, v=Calma, met=Sedentario, clo=Ligera → +2
    (3, 4, 1, 0, 1, 1, 5),
    # ta=Cálida, tr=Cálida, v=Calma, met=Moderado, clo=Normal → +2
    (3, 3, 1, 0, 3, 2, 5),
    # ta=Cálida, tr=Cálida, hr=Muy húmeda, v=Calma, met=Ligero → +2
    (3, 3, 3, 0, 2, 1, 5),
    # ta=Caliente, tr=Caliente, v=Ligera, met=Sedentario, clo=Muy ligera → +2
    (4, 4, 0, 1, 1, 0, 5),

    # ── PMV = 6 : Muy caluroso ──────────────────────────────────────────────
    # ta=Caliente, tr=Caliente, v=Calma, met=Sedentario, clo=Ligera → +3
    (4, 4, 1, 0, 1, 1, 6),
    # ta=Caliente, tr=Caliente, hr=Muy húmeda, v=Calma, met=Sedentario → +3
    (4, 4, 3, 0, 1, 0, 6),
    # ta=Cálida, tr=Cálida, v=Calma, met=Intenso, clo=Normal → +3
    (3, 3, 1, 0, 4, 2, 6),
    # ta=Caliente, tr=Caliente, v=Calma, met=Moderado, clo=Muy ligera → +3
    (4, 4, 1, 0, 3, 0, 6),

    # ── Efecto de la velocidad del aire (enfriamiento convectivo) ───────────
    (3, 3, 2, 3, 1, 1, 3),   # Cálido + Alta vel → Neutro
    (4, 4, 1, 3, 1, 0, 3),   # Caliente + Alta vel + Muy ligera → Neutro
    (2, 2, 1, 3, 4, 1, 3),   # Neutro + Alta vel + Intenso → Neutro
    (1, 1, 0, 3, 4, 0, 2),   # Frío + Alta vel + Intenso → Lig. fresco
    (0, 0, 0, 3, 4, 1, 1),   # Muy fría + Alta vel + Intenso → Fresco

    # ── Efecto del aislamiento de la ropa (clo) ─────────────────────────────
    (1, 1, 1, 0, 1, 3, 3),   # Fría + Abrigada + Sedentario → Neutro
    (0, 0, 1, 0, 1, 3, 1),   # Muy fría + Abrigada → Fresco
    (2, 2, 1, 0, 1, 3, 4),   # Neutra + Abrigada → Lig. caluroso
    (3, 3, 1, 1, 1, 3, 5),   # Cálida + Abrigada → Caluroso
    (4, 4, 1, 0, 1, 3, 6),   # Caliente + Abrigada → Muy caluroso

    # ── Efecto de la temperatura radiante (tᵣ diferente de tₐ) ─────────────
    (2, 4, 1, 0, 1, 1, 5),   # ta=Neutra + tr=Caliente (ventana solar) → Caluroso
    (2, 0, 1, 0, 1, 2, 1),   # ta=Neutra + tr=Muy fría (pared fría) → Fresco
    (1, 4, 1, 0, 1, 2, 3),   # ta=Fría + tr=Caliente (sol intenso) → Neutro
    (4, 0, 1, 0, 1, 2, 3),   # ta=Caliente + tr=Muy fría → Neutro

    # ── Efecto de la tasa metabólica ────────────────────────────────────────
    (2, 2, 1, 0, 4, 0, 5),   # Neutra + Intenso + Muy ligera → Caluroso
    (1, 1, 1, 1, 4, 1, 3),   # Fría + Intenso + Ligera → Neutro
    (2, 2, 1, 0, 0, 2, 2),   # Neutra + Reposo + Normal → Lig. fresco
    (0, 0, 1, 0, 4, 2, 2),   # Muy fría + Intenso + Normal → Lig. fresco

    # ── Escenarios ISO 7730 Tabla A.5 ────────────────────────────────────────
    # Aula de preescolar — invierno (20 °C, 1.0 clo, 1.4 met) → Cat B (Neutro)
    (2, 2, 1, 0, 2, 2, 3),
    # Gran almacén — verano (23 °C, 0.5 clo, 1.6 met) → Cat B
    (2, 2, 1, 1, 2, 1, 3),
    # Cafetería — invierno (22 °C, 1.0 clo, 1.2 met, v=0.21 m/s) → Cat C
    (2, 2, 1, 1, 1, 2, 3),
]


def get_subset_rules() -> list[tuple]:
    """Retorna el subconjunto representativo de ~60 reglas."""
    return list(_SUBSET_RULES)


# ══════════════════════════════════════════════════════════════════
#  Conversión a texto legible
# ══════════════════════════════════════════════════════════════════

def rule_to_text(rule: tuple) -> str:
    """Convierte una regla (índices) a texto lingüístico legible."""
    ta_i, tr_i, hr_i, v_i, met_i, clo_i, pmv_i = rule
    return (
        f"SI tₐ es {TA_NAMES[ta_i]} "
        f"Y tᵣ es {TR_NAMES[tr_i]} "
        f"Y HR es {HR_NAMES[hr_i]} "
        f"Y v es {V_NAMES[v_i]} "
        f"Y M es {MET_NAMES[met_i]} "
        f"Y clo es {CLO_NAMES[clo_i]} "
        f"→ PMV es {PMV_NAMES[pmv_i]}"
    )


def get_rule_names() -> dict:
    """Retorna los diccionarios de nombres para cada variable."""
    return {
        "ta":  TA_NAMES,
        "tr":  TR_NAMES,
        "hr":  HR_NAMES,
        "v":   V_NAMES,
        "met": MET_NAMES,
        "clo": CLO_NAMES,
        "pmv": PMV_NAMES,
    }


# ══════════════════════════════════════════════════════════════════
#  Parser de reglas personalizadas (entrada del usuario)
# ══════════════════════════════════════════════════════════════════

def parse_custom_rules(rules_text: str) -> tuple[list, list]:
    """
    Parsea reglas personalizadas en formato CSV de 7 valores por línea.

    Formato: ta, tr, hr, v, met, clo, pmv
    Ejemplo: 2, 2, 1, 0, 1, 2, 3

    Retorna: (reglas_válidas, lista_de_errores)
    """
    valid_rules: list[tuple] = []
    errors: list[str] = []
    limits = [4, 4, 3, 3, 4, 3, 6]  # índice máximo de cada variable

    for lineno, line in enumerate(rules_text.strip().split("\n"), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            parts = [int(p.strip()) for p in line.split(",")]
            if len(parts) != 7:
                errors.append(f"Línea {lineno}: se esperaban 7 valores, "
                               f"se encontraron {len(parts)}")
                continue
            names_ = ["ta", "tr", "hr", "v", "met", "clo", "pmv"]
            ok = True
            for i, (val, lim, nm) in enumerate(zip(parts, limits, names_)):
                if not (0 <= val <= lim):
                    errors.append(f"Línea {lineno}: {nm}={val} fuera de [0, {lim}]")
                    ok = False
            if ok:
                valid_rules.append(tuple(parts))
        except ValueError:
            errors.append(f"Línea {lineno}: formato inválido → '{line}'")

    return valid_rules, errors


def custom_rules_template() -> str:
    """Retorna una plantilla de ejemplo para reglas personalizadas."""
    return "\n".join([
        "# Reglas personalizadas — 7 índices por línea: ta, tr, hr, v, met, clo, pmv",
        "# ta  : 0=Muy fría  1=Fría  2=Neutra  3=Cálida  4=Caliente",
        "# tr  : 0=Muy fría  1=Fría  2=Neutra  3=Cálida  4=Caliente",
        "# hr  : 0=Seca  1=Confortable  2=Húmeda  3=Muy húmeda",
        "# v   : 0=Calma  1=Ligera  2=Moderada  3=Alta",
        "# met : 0=Reposo  1=Sedentario  2=Ligero  3=Moderado  4=Intenso",
        "# clo : 0=Muy ligera  1=Ligera  2=Normal  3=Abrigada",
        "# pmv : 0=Muy frío  1=Fresco  2=Lig.fresco  3=Neutro",
        "#       4=Lig.caluroso  5=Caluroso  6=Muy caluroso",
        "#",
        "2, 2, 1, 0, 1, 2, 3",   # Neutra/Neutra/Confort/Calma/Sed./Normal → Neutro
        "3, 3, 2, 0, 2, 1, 4",   # Cálida/Cálida/Húmeda/Calma/Ligero/Ligera → Lig. cal
        "0, 0, 0, 2, 0, 1, 0",   # Muy fría/Muy fría/Seca/Moderada/Reposo → Muy frío
    ])
