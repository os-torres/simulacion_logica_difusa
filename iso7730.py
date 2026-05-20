"""
iso7730.py
----------
Implementación analítica de la norma ISO 7730:2005 (UNE-EN ISO 7730:2006).

Secciones implementadas:
  §4.1  Cálculo del PMV (Predicted Mean Vote) — Ecuaciones (1)–(4)
  §5    Cálculo del PPD (Predicted Percentage Dissatisfied) — Ecuación (5)
  §6.2  Tasa de corriente de aire (DR) — Ecuación (6)
  A.1   Categorías de bienestar térmico A / B / C — Tabla A.1

Todas las ecuaciones, símbolos y rangos de validez se corresponden
exactamente con los indicados en la norma.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

# ──────────────────────────────────────────────────────────────────
#  Constantes y rangos de validez  (ISO 7730 §4.1)
# ──────────────────────────────────────────────────────────────────

ComfortCategory = Literal["A", "B", "C", "Fuera de categoría"]

# Rango de uso recomendado del PMV  (ISO 7730 §4.1)
PMV_RECOMMENDED_RANGE = (-2.0, 2.0)

# Rangos de validez de los 6 parámetros fundamentales (ISO 7730 §4.1)
INPUT_VALID_RANGES: dict[str, tuple[float, float]] = {
    "ta":  (10.0, 30.0),   # temperatura del aire, °C
    "tr":  (10.0, 40.0),   # temperatura radiante media, °C
    "vr":  (0.0,  1.0),    # velocidad relativa del aire, m/s
    "rh":  (0.0,  100.0),  # humedad relativa, %
    "met": (0.8,  4.0),    # tasa metabólica, MET  (1 MET = 58.15 W/m²)
    "clo": (0.0,  2.0),    # aislamiento de la ropa, clo  (1 clo = 0.155 m²K/W)
}

# Categorías ISO 7730 Tabla A.1  —  (nombre, pmv_lo, pmv_hi, ppd_max)
_COMFORT_CATEGORIES: list[tuple[str, float, float, float]] = [
    ("A", -0.2, +0.2,  6.0),
    ("B", -0.5, +0.5, 10.0),
    ("C", -0.7, +0.7, 15.0),
]


# ──────────────────────────────────────────────────────────────────
#  Resultado estructurado
# ──────────────────────────────────────────────────────────────────

@dataclass
class PMVResult:
    pmv:           float              # Índice PMV  ∈ [-3, +3]
    ppd:           float              # Porcentaje de insatisfechos [%]
    category:      ComfortCategory    # Categoría ISO 7730 A / B / C
    inputs_valid:  bool               # True si todos los inputs están en rango
    warnings:      list[str] = field(default_factory=list)

    @property
    def pmv_label(self) -> str:
        """Etiqueta lingüística PMV conforme a Tabla 1 de ISO 7730:2005."""
        return pmv_to_label(self.pmv)


# ──────────────────────────────────────────────────────────────────
#  Presión de vapor de agua  (Anexo D, ISO 7730)
# ──────────────────────────────────────────────────────────────────

def saturated_pressure_kpa(ta: float) -> float:
    """Presión de vapor saturado (kPa) según la función del Anexo D."""
    return math.exp(16.6536 - 4030.183 / (ta + 235.0))


def vapor_pressure_pa(ta: float, rh: float) -> float:
    """
    Presión parcial del vapor de agua pₐ (Pa).
    Ecuación del Anexo D, línea 150:  pₐ = RH × 10 × ps(tₐ)
    """
    return rh * 10.0 * saturated_pressure_kpa(ta)


# ──────────────────────────────────────────────────────────────────
#  Temperatura superficial de la ropa y coef. convectivo
#  ISO 7730 §4.1 Ecuaciones (2)–(4) — solución iterativa (Anexo D)
# ──────────────────────────────────────────────────────────────────

def _solve_tcl(
    ta: float, tr: float, vr: float,
    icl: float, fcl: float, mw: float,
) -> tuple[float, float]:
    """
    Calcula la temperatura superficial de la ropa (tₗₗ, °C) y el
    coeficiente de transmisión de calor por convección (hₗ, W/m²K)
    mediante el proceso iterativo del Anexo D (ISO 7730).

    Criterio de convergencia: |xₙ − xf| < 1.5·10⁻⁴  (iteraciones máx.: 150)
    """
    hcf  = 12.1 * math.sqrt(vr)                          # convección forzada
    taa  = ta + 273.0                                      # temperatura aire en K
    tra  = tr + 273.0                                      # temperatura radiante en K
    # primera estimación — Anexo D ISO 7730 (temperaturas en K)
    tcla = taa + (35.5 - ta) / (3.5 * (6.45 * icl + 0.1))

    p1 = icl * fcl
    p2 = p1 * 3.96
    p3 = p1 * 100.0
    p4 = p1 * taa
    p5 = 308.7 - 0.028 * mw + p2 * (tra / 100.0) ** 4

    xn = tcla / 100.0
    xf = xn
    hc = hcf

    for _ in range(150):
        xf  = (xf + xn) / 2.0
        hcn = 2.38 * abs(100.0 * xf - taa) ** 0.25       # convección natural
        hc  = max(hcf, hcn)
        xn  = (p5 + p4 * hc - p2 * xf ** 4) / (100.0 + p3 * hc)
        if abs(xn - xf) < 1.5e-4:
            break

    tcl = 100.0 * xn - 273.0
    return tcl, hc


# ──────────────────────────────────────────────────────────────────
#  PMV  —  Ecuación (1), ISO 7730 §4.1
# ──────────────────────────────────────────────────────────────────

def compute_pmv(
    ta:  float,        # temperatura del aire (°C)
    tr:  float,        # temperatura radiante media (°C)
    vr:  float,        # velocidad relativa del aire (m/s)
    rh:  float,        # humedad relativa (%)
    met: float,        # tasa metabólica (MET;  1 MET = 58.15 W/m²)
    clo: float,        # aislamiento de la ropa (clo;  1 clo = 0.155 m²K/W)
    wme: float = 0.0,  # trabajo mecánico externo (MET; 0 para actividades comunes)
) -> float:
    """
    Voto Medio Estimado (PMV) conforme a la Ecuación (1) de ISO 7730:2005.

    La función reproduce fielmente el código BASIC del Anexo D de la norma.

    Retorna: PMV ∈ ℝ  (típicamente entre −3 y +3 dentro del dominio válido)
    """
    # ── Conversiones de unidades ────────────────────────────────────
    m   = met * 58.15          # W/m²  — tasa metabólica
    w   = wme * 58.15          # W/m²  — trabajo mecánico
    mw  = m - w                # W/m²  — producción neta de calor
    icl = clo * 0.155          # m²K/W — aislamiento de la ropa
    pa  = vapor_pressure_pa(ta, rh)   # Pa

    # ── Factor de superficie de la ropa  [Ecuación (4)] ────────────
    fcl = 1.00 + 1.290 * icl if icl <= 0.078 else 1.05 + 0.645 * icl

    # ── Temperatura de la ropa y coef. convectivo  [Ecs. (2)–(3)] ──
    tcl, hc = _solve_tcl(ta, tr, vr, icl, fcl, mw)

    # ── Componentes de pérdida de calor  [Ecuación (1)] ────────────
    hl1 = 3.05e-3  * (5733.0 - 6.99 * mw - pa)               # difusión cutánea
    hl2 = max(0.0, 0.42 * (mw - 58.15))                       # sudor (confort)
    hl3 = 1.7e-5   * m * (5867.0 - pa)                        # respiración latente
    hl4 = 0.0014   * m * (34.0 - ta)                          # respiración seca
    hl5 = 3.96e-8  * fcl * ((tcl + 273.0)**4 - (tr + 273.0)**4)  # radiación
    hl6 = fcl * hc * (tcl - ta)                                # convección

    # ── Coeficiente de sensación térmica  [Ecuación (1)] ───────────
    ts = 0.303 * math.exp(-0.036 * m) + 0.028

    return float(ts * (mw - hl1 - hl2 - hl3 - hl4 - hl5 - hl6))


# ──────────────────────────────────────────────────────────────────
#  PPD  —  Ecuación (5), ISO 7730 §5
# ──────────────────────────────────────────────────────────────────

def compute_ppd(pmv: float) -> float:
    """
    Porcentaje Estimado de Insatisfechos (PPD).
    PPD = 100 − 95 · exp(−0.03353 · PMV⁴ − 0.2179 · PMV²)

    Mínimo teórico: 5 % (PMV = 0)
    """
    return float(100.0 - 95.0 * math.exp(-0.03353 * pmv**4 - 0.2179 * pmv**2))


# ──────────────────────────────────────────────────────────────────
#  Tasa de corriente de aire  —  Ecuación (6), ISO 7730 §6.2
# ──────────────────────────────────────────────────────────────────

def compute_dr(
    ta_local: float,    # temperatura local del aire (20–26 °C)
    va_local: float,    # velocidad local media del aire (m/s, < 0.5)
    tu:       float = 40.0,  # intensidad de turbulencia local (%), default 40 %
) -> float:
    """
    Tasa de corriente de aire (DR, %).
    DR = (34 − tₐ,ₗ) · (vₐ,ₗ − 0.05)^0.62 · (0.37 · vₐ,ₗ · Tu + 3.14)

    Límites: vₐ,ₗ ≥ 0.05 m/s  y  DR ≤ 100 %
    """
    va = max(va_local, 0.05)
    dr = (34.0 - ta_local) * (va - 0.05)**0.62 * (0.37 * va * tu + 3.14)
    return float(min(100.0, max(0.0, dr)))


# ──────────────────────────────────────────────────────────────────
#  Categoría de bienestar térmico  —  Tabla A.1, ISO 7730
# ──────────────────────────────────────────────────────────────────

def get_comfort_category(pmv: float, ppd: float | None = None) -> ComfortCategory:
    """
    Determina la categoría A / B / C según la Tabla A.1 de ISO 7730:2005.

    Criterios (sólo PMV y PPD global — sin incomodidad local):
      A: −0.2 < PMV < +0.2  |  PPD < 6 %
      B: −0.5 < PMV < +0.5  |  PPD < 10 %
      C: −0.7 < PMV < +0.7  |  PPD < 15 %
    """
    if ppd is None:
        ppd = compute_ppd(pmv)
    for cat, lo, hi, ppd_lim in _COMFORT_CATEGORIES:
        if lo < pmv < hi and ppd < ppd_lim:
            return cat
    return "Fuera de categoría"


# ──────────────────────────────────────────────────────────────────
#  Etiqueta lingüística PMV  —  Tabla 1, ISO 7730:2005
# ──────────────────────────────────────────────────────────────────

def pmv_to_label(pmv: float) -> str:
    """
    Etiqueta lingüística conforme a la escala de 7 niveles, Tabla 1.

    +3  Muy caluroso   |  −1  Ligeramente fresco
    +2  Caluroso       |  −2  Fresco
    +1  Lig. caluroso  |  −3  Frío
     0  Neutro
    """
    if pmv <= -2.5: return "Muy frío"
    if pmv <= -1.5: return "Fresco"
    if pmv <= -0.5: return "Lig. fresco"
    if pmv <   0.5: return "Neutro"
    if pmv <   1.5: return "Lig. caluroso"
    if pmv <   2.5: return "Caluroso"
    return "Muy caluroso"


# ──────────────────────────────────────────────────────────────────
#  Validación de entradas
# ──────────────────────────────────────────────────────────────────

def validate_inputs(
    ta: float, tr: float, vr: float,
    rh: float, met: float, clo: float,
) -> tuple[bool, list[str]]:
    """Verifica que los 6 parámetros estén dentro del dominio ISO 7730 §4.1."""
    warnings = []
    values = {"ta": ta, "tr": tr, "vr": vr, "rh": rh, "met": met, "clo": clo}
    for param, val in values.items():
        lo, hi = INPUT_VALID_RANGES[param]
        if not (lo <= val <= hi):
            warnings.append(
                f"⚠ {param} = {val} fuera del rango ISO 7730 [{lo}, {hi}]"
            )
    return len(warnings) == 0, warnings


# ──────────────────────────────────────────────────────────────────
#  Evaluación completa (PMV + PPD + categoría + validación)
# ──────────────────────────────────────────────────────────────────

def evaluate_comfort(
    ta:  float,
    tr:  float,
    vr:  float,
    rh:  float,
    met: float,
    clo: float,
    wme: float = 0.0,
) -> PMVResult:
    """
    Calcula PMV, PPD, categoría ISO 7730 y valida los parámetros de entrada.

    Parámetros
    ----------
    ta  : temperatura del aire (°C)
    tr  : temperatura radiante media (°C)
    vr  : velocidad relativa del aire (m/s)
    rh  : humedad relativa (%)
    met : tasa metabólica (MET)
    clo : aislamiento de la ropa (clo)
    wme : trabajo mecánico externo (MET); 0 para actividades normales

    Retorna
    -------
    PMVResult con pmv, ppd, category, inputs_valid, warnings
    """
    valid, warnings = validate_inputs(ta, tr, vr, rh, met, clo)

    pmv = compute_pmv(ta, tr, vr, rh, met, clo, wme)
    ppd = compute_ppd(pmv)
    cat = get_comfort_category(pmv, ppd)

    if not (PMV_RECOMMENDED_RANGE[0] <= pmv <= PMV_RECOMMENDED_RANGE[1]):
        warnings.append(
            f"ℹ PMV = {pmv:.2f} fuera del rango de uso recomendado "
            f"[{PMV_RECOMMENDED_RANGE[0]}, {PMV_RECOMMENDED_RANGE[1]}]"
        )

    return PMVResult(
        pmv=round(pmv, 4),
        ppd=round(ppd, 2),
        category=cat,
        inputs_valid=valid,
        warnings=warnings,
    )


# ──────────────────────────────────────────────────────────────────
#  Temperatura operativa  (aproximación para ventilación moderada)
# ──────────────────────────────────────────────────────────────────

def operative_temperature(ta: float, tr: float, vr: float = 0.1) -> float:
    """
    Temperatura operativa tₒ (°C).
    Aproximación lineal válida para velocidades < 0.2 m/s: tₒ ≈ (tₐ + tᵣ) / 2.
    Para velocidades mayores se usa ponderación por coeficiente de convección.
    """
    if vr < 0.2:
        return (ta + tr) / 2.0
    # Ponderación por coeficiente radiante (hr≈4) y convectivo (hc=12.1√vr)
    hr = 4.0
    hc = 12.1 * math.sqrt(vr)
    return (hr * tr + hc * ta) / (hr + hc)
