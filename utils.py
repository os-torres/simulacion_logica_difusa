"""
utils.py
--------
Funciones auxiliares: casos de prueba, validación de entradas, formateo
de resultados y tabla descriptiva de variables.

Todos los casos de prueba incluyen los 6 parámetros ISO 7730:2005.
"""

from __future__ import annotations

from iso7730 import evaluate_comfort, pmv_to_label, get_comfort_category

# ══════════════════════════════════════════════════════════════════
#  Configuración por defecto
# ══════════════════════════════════════════════════════════════════

DEFAULT_CONFIG: dict = {
    "mf_type":     "trimf_trap",   # 'trimf_trap' | 'gauss_trap'
    "rule_mode":   "all",          # 'all' | 'subset' | 'custom'
    "sugeno_type": "constant",     # 'constant' | 'linear'
}


def get_default_config() -> dict:
    return dict(DEFAULT_CONFIG)


# ══════════════════════════════════════════════════════════════════
#  Rangos de las variables de entrada (para sliders de la UI)
# ══════════════════════════════════════════════════════════════════

VARIABLE_RANGES: dict[str, dict] = {
    "ta":  {"min": 10.0, "max": 35.0, "default": 22.0, "step": 0.5,  "units": "°C"},
    "tr":  {"min": 10.0, "max": 40.0, "default": 22.0, "step": 0.5,  "units": "°C"},
    "hr":  {"min": 20.0, "max": 80.0, "default": 50.0, "step": 1.0,  "units": "%"},
    "v":   {"min":  0.0, "max":  1.0, "default":  0.1, "step": 0.05, "units": "m/s"},
    "met": {"min":  0.8, "max":  4.0, "default":  1.2, "step": 0.1,  "units": "MET"},
    "clo": {"min":  0.0, "max":  2.0, "default":  1.0, "step": 0.05, "units": "clo"},
}


def get_variable_ranges() -> dict:
    return dict(VARIABLE_RANGES)


# ══════════════════════════════════════════════════════════════════
#  Validación de entradas
# ══════════════════════════════════════════════════════════════════

def validate_inputs(inputs: dict) -> tuple[bool, list[str]]:
    """Valida que todas las entradas estén dentro del rango definido."""
    errors: list[str] = []
    for var, info in VARIABLE_RANGES.items():
        val = inputs.get(var)
        if val is None:
            errors.append(f"Falta la variable '{var}'")
            continue
        if not (info["min"] <= val <= info["max"]):
            errors.append(
                f"'{var}' = {val} {info['units']} fuera de "
                f"[{info['min']}, {info['max']}] {info['units']}"
            )
    return len(errors) == 0, errors


# ══════════════════════════════════════════════════════════════════
#  Casos de prueba predefinidos
#  (alineados con escenarios de ISO 7730:2005 Tabla A.5)
# ══════════════════════════════════════════════════════════════════

_TEST_CASES: list[dict] = [
    {
        "nombre":      "Caso 1 — Oficina verano",
        "descripcion": (
            "Trabajador sedentario en despacho individual, verano. "
            "Según ISO 7730 Tabla A.5: temperatura operativa 24.5 °C ± 1.5 °C "
            "(Cat. B). Ropa ligera de verano (0.5 clo)."
        ),
        "inputs": {
            "ta":  26.0,   # °C  — Cálida
            "tr":  26.0,   # °C  — igual que tₐ (paredes neutras)
            "hr":  60.0,   # %   — Confortable/Húmeda
            "v":    0.1,   # m/s — Calma
            "met":  1.2,   # MET — Sedentario (oficina)
            "clo":  0.5,   # clo — Verano (Tabla C.1: camisa mc, pantalón ligero)
        },
        "pmv_esperado_label": "Lig. caluroso (PMV ≈ +0.46, Cat B)",
        "iso_ref": "Tabla A.5 — Despacho, verano, Cat B: 24.5±1.5 °C",
    },
    {
        "nombre":      "Caso 2 — Aula invierno",
        "descripcion": (
            "Estudiante en aula, actividad sedentaria, invierno. "
            "ISO 7730 Tabla A.5: 20 °C ± 1 °C (Cat A) o 22 °C ± 2.5 °C (Cat B). "
            "Ropa de invierno (1.0 clo)."
        ),
        "inputs": {
            "ta":  20.0,   # °C  — Neutra (límite frío)
            "tr":  19.0,   # °C  — Ligeramente inferior (paredes más frías)
            "hr":  40.0,   # %   — Confortable (invierno seco)
            "v":    0.15,  # m/s — Calma/Ligera
            "met":  1.2,   # MET — Sedentario (aula)
            "clo":  1.0,   # clo — Invierno (Tabla C.1: ropa de invierno estándar)
        },
        "pmv_esperado_label": "Lig. fresco (PMV ≈ −0.60, Cat C)",
        "iso_ref": "Tabla A.5 — Aula, invierno, Cat A: 20±1 °C",
    },
    {
        "nombre":      "Caso 3 — Gimnasio activo",
        "descripcion": (
            "Persona con actividad física intensa (deporte). "
            "PMV esperado muy alto por la tasa metabólica elevada. "
            "Ropa deportiva muy ligera (0.3 clo)."
        ),
        "inputs": {
            "ta":  22.0,   # °C  — Neutra
            "tr":  22.0,   # °C  — igual que tₐ
            "hr":  50.0,   # %   — Confortable
            "v":    0.5,   # m/s — Ligera (ventilación moderada)
            "met":  3.5,   # MET — Intenso (deporte: ISO 7730 Tabla B.1 ≈200W/m²)
            "clo":  0.3,   # clo — Muy ligera (ropa deportiva)
        },
        "pmv_esperado_label": "Lig. caluroso (PMV ≈ +1.35, fuera Cat)",
        "iso_ref": "Tabla B.1 — Actividad intensa > 3 MET",
    },
    {
        "nombre":      "Caso 4 — Zona de confort óptima",
        "descripcion": (
            "Condiciones óptimas de confort neutro según ISO 7730. "
            "PMV ≈ 0, PPD ≤ 5 %, categoría A. "
            "PMV analítico de referencia: ≈ +0.09 (Cat A)."
        ),
        "inputs": {
            "ta":  22.0,   # °C  — Neutra
            "tr":  22.0,   # °C  — igual que tₐ
            "hr":  50.0,   # %   — Confortable
            "v":    0.1,   # m/s — Calma
            "met":  1.2,   # MET — Sedentario
            "clo":  1.0,   # clo — Normal (invierno/otoño)
        },
        "pmv_esperado_label": "Neutro (PMV ≈ +0.09, Cat A)",
        "iso_ref": "ISO 7730 §4.2 — PMV ≈ 0 → condición neutra óptima",
    },
]


def get_test_cases() -> list[dict]:
    """Retorna los 4 casos de prueba predefinidos con PMV analítico calculado."""
    cases = []
    for c in _TEST_CASES:
        inp = c["inputs"]
        iso_result = evaluate_comfort(
            ta=inp["ta"], tr=inp["tr"], vr=inp["v"],
            rh=inp["hr"], met=inp["met"], clo=inp["clo"],
        )
        case_copy = dict(c)
        case_copy["pmv_analitico"] = iso_result.pmv
        case_copy["ppd_analitico"] = iso_result.ppd
        case_copy["categoria_iso"] = iso_result.category
        cases.append(case_copy)
    return cases


# ══════════════════════════════════════════════════════════════════
#  Formateo de resultados
# ══════════════════════════════════════════════════════════════════

def pmv_to_color(pmv: float) -> str:
    """Color HEX representativo del nivel PMV para la UI."""
    if pmv <= -2.0: return "#1565C0"   # Azul oscuro
    if pmv <= -1.0: return "#42A5F5"   # Azul claro
    if pmv <= -0.5: return "#80DEEA"   # Celeste
    if pmv <   0.5: return "#66BB6A"   # Verde (confort)
    if pmv <   1.5: return "#FFCA28"   # Amarillo
    if pmv <   2.5: return "#FF7043"   # Naranja
    return "#B71C1C"                   # Rojo oscuro


def ppd_to_color(ppd: float) -> str:
    """Color HEX para el nivel de PPD."""
    if ppd < 6:  return "#66BB6A"   # Verde — Categoría A
    if ppd < 10: return "#FFCA28"   # Amarillo — Categoría B
    if ppd < 15: return "#FF9800"   # Naranja — Categoría C
    return "#F44336"                 # Rojo — Fuera de categoría


def category_color(cat: str) -> str:
    """Color HEX para la categoría ISO 7730."""
    return {"A": "#66BB6A", "B": "#FFCA28", "C": "#FF9800"}.get(cat, "#F44336")


def format_result_table(mam_result: dict, sug_result: dict) -> list[dict]:
    """Genera tabla comparativa Mamdani vs Sugeno."""
    m = mam_result["pmv_crisp"]
    s = sug_result["pmv_crisp"]
    return [
        {
            "Métrica":          "PMV (valor numérico)",
            "Mamdani":          f"{m:.4f}",
            "Sugeno":           f"{s:.4f}",
            "Diferencia |Δ|":   f"{abs(m - s):.4f}",
        },
        {
            "Métrica":          "Categoría lingüística",
            "Mamdani":          mam_result["pmv_label"],
            "Sugeno":           sug_result["pmv_label"],
            "Diferencia |Δ|":   "—" if mam_result["pmv_label"] == sug_result["pmv_label"] else "≠",
        },
        {
            "Métrica":          "Reglas activas",
            "Mamdani":          str(mam_result["n_active"]),
            "Sugeno":           str(sug_result["n_active"]),
            "Diferencia |Δ|":   "—",
        },
    ]


# ══════════════════════════════════════════════════════════════════
#  Tabla descriptiva de variables (para el informe)
# ══════════════════════════════════════════════════════════════════

def get_variable_table() -> list[dict]:
    """
    Tabla descriptiva completa de las 6 variables de entrada + salida PMV,
    alineada con ISO 7730:2005 §4.1.
    """
    return [
        {
            "Variable":     "Temperatura del aire (tₐ)",
            "Símbolo ISO":  "tₐ",
            "Descripción":  "Temperatura seca del aire interior medida a la altura de los ocupantes",
            "Rango":        "10–35",
            "Unidad":       "°C",
            "Rango ISO":    "10–30 °C",
            "Conjuntos":    "Muy fría / Fría / Neutra / Cálida / Caliente",
            "Tipos MF":     "Trapezoidal (extremos) + Triangular o Gaussiana",
            "Ref. ISO":     "§4.1",
        },
        {
            "Variable":     "Temperatura radiante media (tᵣ)",
            "Símbolo ISO":  "tᵣ",
            "Descripción":  "Temperatura de un recinto negro imaginario con el mismo intercambio de calor por radiación",
            "Rango":        "10–40",
            "Unidad":       "°C",
            "Rango ISO":    "10–40 °C",
            "Conjuntos":    "Muy fría / Fría / Neutra / Cálida / Caliente",
            "Tipos MF":     "Trapezoidal (extremos) + Triangular o Gaussiana",
            "Ref. ISO":     "§4.1",
        },
        {
            "Variable":     "Humedad relativa (HR)",
            "Símbolo ISO":  "pₐ (proxy)",
            "Descripción":  "Porcentaje de vapor de agua en el aire. Proxy de pₐ; pequeño efecto en PMV (Anexo F ISO 7730)",
            "Rango":        "20–80",
            "Unidad":       "%",
            "Rango ISO":    "pₐ: 0–2700 Pa",
            "Conjuntos":    "Seca / Confortable / Húmeda / Muy húmeda",
            "Tipos MF":     "Trapezoidal (extremos) + Triangular o Gaussiana",
            "Ref. ISO":     "§4.1 + Anexo F",
        },
        {
            "Variable":     "Velocidad del aire (v)",
            "Símbolo ISO":  "vₐᵣ",
            "Descripción":  "Velocidad relativa del aire respecto al ocupante. Produce enfriamiento convectivo",
            "Rango":        "0–1.0",
            "Unidad":       "m/s",
            "Rango ISO":    "0–1 m/s",
            "Conjuntos":    "Calma / Ligera / Moderada / Alta",
            "Tipos MF":     "Trapezoidal (extremos) + Triangular o Gaussiana",
            "Ref. ISO":     "§4.1, §6.2",
        },
        {
            "Variable":     "Tasa metabólica (M)",
            "Símbolo ISO":  "M",
            "Descripción":  "Producción interna de calor del cuerpo según la actividad física realizada",
            "Rango":        "0.8–4.0",
            "Unidad":       "MET",
            "Rango ISO":    "0.8–4 MET (46–232 W/m²)",
            "Conjuntos":    "Reposo / Sedentario / Ligero / Moderado / Intenso",
            "Tipos MF":     "Trapezoidal (extremos) + Triangular o Gaussiana",
            "Ref. ISO":     "§4.1 + Tabla B.1",
        },
        {
            "Variable":     "Aislamiento de la ropa (clo)",
            "Símbolo ISO":  "Iₗₗ",
            "Descripción":  "Resistencia térmica de la vestimenta del ocupante. Fuerte efecto sobre el PMV",
            "Rango":        "0–2.0",
            "Unidad":       "clo",
            "Rango ISO":    "0–2 clo (0–0.31 m²K/W)",
            "Conjuntos":    "Muy ligera / Ligera / Normal / Abrigada",
            "Tipos MF":     "Trapezoidal (extremos) + Triangular o Gaussiana",
            "Ref. ISO":     "§4.1 + Tablas C.1–C.3",
        },
        {
            "Variable":     "Confort térmico (PMV)",
            "Símbolo ISO":  "PMV",
            "Descripción":  "Voto Medio Estimado. Índice de percepción térmica promedio (Fanger, 1970)",
            "Rango":        "−3 a +3",
            "Unidad":       "PMV",
            "Rango ISO":    "−2 a +2 (uso recomendado §4.1)",
            "Conjuntos":    "Muy frío / Fresco / Lig.fresco / Neutro / Lig.caluroso / Caluroso / Muy caluroso",
            "Tipos MF":     "Trapezoidal (extremos) + Triangular — solo salida Mamdani",
            "Ref. ISO":     "§4.1 + Tabla 1",
        },
    ]
