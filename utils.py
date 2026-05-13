"""
utils.py
--------
Funciones auxiliares: casos de prueba, validación, configuración por defecto
y formateo de resultados.
"""

from __future__ import annotations

# ─────────────────────────────────────────────
#  Configuración por defecto
# ─────────────────────────────────────────────

DEFAULT_CONFIG: dict = {
    'mf_type':     'trimf_trap',  # 'trimf_trap' | 'gauss_trap'
    'rule_mode':   'all',         # 'all' | 'subset' | 'custom'
    'sugeno_type': 'constant',    # 'constant' | 'linear'
}


def get_default_config() -> dict:
    """Retorna una copia de la configuración por defecto."""
    return dict(DEFAULT_CONFIG)


# ─────────────────────────────────────────────
#  Casos de prueba predefinidos
# ─────────────────────────────────────────────

_TEST_CASES: list[dict] = [
    {
        'nombre':      'Caso 1 — Oficina verano',
        'descripcion': 'Trabajador sedentario en oficina con calor y alta humedad',
        'inputs': {
            'temperatura': 28.0,   # °C  — Cálido
            'humedad':     65.0,   # %   — Húmeda
            'velocidad':    0.1,   # m/s — Calma
            'actividad':    1.2,   # MET — Sedentaria
        },
        'pmv_esperado': 'Lig. cálido',
        'icono': '🏢',
    },
    {
        'nombre':      'Caso 2 — Gimnasio activo',
        'descripcion': 'Persona con actividad intensa en ambiente templado',
        'inputs': {
            'temperatura': 22.0,   # °C  — Neutro/Fresco
            'humedad':     50.0,   # %   — Confortable
            'velocidad':    0.5,   # m/s — Suave
            'actividad':    3.5,   # MET — Intensa
        },
        'pmv_esperado': 'Cálido',
        'icono': '🏋️',
    },
    {
        'nombre':      'Caso 3 — Aula con frío',
        'descripcion': 'Estudiante con actividad ligera en aula fría y seca',
        'inputs': {
            'temperatura': 16.0,   # °C  — Fresco/Frío
            'humedad':     40.0,   # %   — Confortable/Seca
            'velocidad':    0.2,   # m/s — Calma/Suave
            'actividad':    1.5,   # MET — Ligera
        },
        'pmv_esperado': 'Frío / Lig. frío',
        'icono': '🎓',
    },
]


def get_test_cases() -> list[dict]:
    """Retorna los 3 casos de prueba predefinidos."""
    return list(_TEST_CASES)


# ─────────────────────────────────────────────
#  Rangos de variables
# ─────────────────────────────────────────────

VARIABLE_RANGES: dict = {
    'temperatura': {'min': 10.0,  'max': 40.0,  'default': 25.0,  'step': 0.5,  'units': '°C'},
    'humedad':     {'min': 20.0,  'max': 80.0,  'default': 50.0,  'step': 1.0,  'units': '%'},
    'velocidad':   {'min': 0.0,   'max': 1.5,   'default': 0.1,   'step': 0.05, 'units': 'm/s'},
    'actividad':   {'min': 1.0,   'max': 4.0,   'default': 1.2,   'step': 0.1,  'units': 'MET'},
}


def get_variable_ranges() -> dict:
    return dict(VARIABLE_RANGES)


# ─────────────────────────────────────────────
#  Validación de entradas
# ─────────────────────────────────────────────

def validate_inputs(inputs: dict) -> tuple[bool, list[str]]:
    """
    Valida que las entradas estén dentro de los rangos definidos.
    Retorna (es_válido, lista_de_errores).
    """
    errors = []
    for var, info in VARIABLE_RANGES.items():
        val = inputs.get(var)
        if val is None:
            errors.append(f"Falta la variable '{var}'")
            continue
        if not (info['min'] <= val <= info['max']):
            errors.append(
                f"'{var}' = {val} {info['units']} fuera de rango "
                f"[{info['min']}, {info['max']}] {info['units']}"
            )
    return (len(errors) == 0), errors


# ─────────────────────────────────────────────
#  Formateo de resultados
# ─────────────────────────────────────────────

def pmv_to_label(pmv: float) -> str:
    """Convierte valor PMV numérico a etiqueta lingüística."""
    if pmv <= -2.5: return 'Muy frío'
    if pmv <= -1.5: return 'Frío'
    if pmv <= -0.5: return 'Lig. frío'
    if pmv <   0.5: return 'Neutro'
    if pmv <   1.5: return 'Lig. cálido'
    if pmv <   2.5: return 'Cálido'
    return 'Muy cálido'


def pmv_to_color(pmv: float) -> str:
    """Retorna un color HEX según el nivel PMV (para UI)."""
    if pmv <= -2.0: return '#1565C0'   # Azul oscuro
    if pmv <= -1.0: return '#42A5F5'   # Azul claro
    if pmv <= -0.5: return '#80DEEA'   # Celeste
    if pmv <   0.5: return '#66BB6A'   # Verde (confort)
    if pmv <   1.5: return '#FFCA28'   # Amarillo
    if pmv <   2.5: return '#FF7043'   # Naranja
    return '#B71C1C'                   # Rojo oscuro


def pmv_to_emoji(pmv: float) -> str:
    """Emoji representativo del nivel de confort."""
    if pmv <= -2.0: return '🥶'
    if pmv <= -1.0: return '❄️'
    if pmv <= -0.5: return '🌬️'
    if pmv <   0.5: return '😊'
    if pmv <   1.5: return '🌤️'
    if pmv <   2.5: return '🌡️'
    return '🔥'


def format_result_table(mam_result: dict, sug_result: dict) -> list[dict]:
    """
    Genera una tabla comparativa entre Mamdani y Sugeno.
    """
    mam_pmv = mam_result['pmv_crisp']
    sug_pmv = sug_result['pmv_crisp']
    diff    = abs(mam_pmv - sug_pmv)

    return [
        {
            'Métrica':         'Valor PMV',
            'Mamdani':         f"{mam_pmv:.4f}",
            'Sugeno':          f"{sug_pmv:.4f}",
            'Diferencia (|Δ|)': f"{diff:.4f}",
        },
        {
            'Métrica':         'Categoría lingüística',
            'Mamdani':         mam_result['pmv_label'],
            'Sugeno':          sug_result['pmv_label'],
            'Diferencia (|Δ|)': '—' if mam_result['pmv_label'] == sug_result['pmv_label'] else '≠',
        },
        {
            'Métrica':         'Reglas activas',
            'Mamdani':         str(len(mam_result['active_rules'])),
            'Sugeno':          str(len(sug_result['active_rules'])),
            'Diferencia (|Δ|)': '—',
        },
    ]


# ─────────────────────────────────────────────
#  Tabla descriptiva de variables
# ─────────────────────────────────────────────

def get_variable_table() -> list[dict]:
    """
    Retorna la tabla descriptiva de variables para el informe.
    """
    return [
        {
            'Variable':    'Temperatura del aire',
            'Descripción': 'Temperatura ambiente medida en el interior del espacio',
            'Rango':       '10 – 40',
            'Unidad':      '°C',
            'Conjuntos':   'Frío / Fresco / Neutro / Cálido / Caluroso',
            'MF usadas':   'Trapezoidal (extremos) + Triangular o Gaussiana (centro)',
        },
        {
            'Variable':    'Humedad relativa',
            'Descripción': 'Porcentaje de vapor de agua en el aire interior',
            'Rango':       '20 – 80',
            'Unidad':      '%',
            'Conjuntos':   'Seca / Confortable / Húmeda / Muy húmeda',
            'MF usadas':   'Trapezoidal (extremos) + Triangular o Gaussiana (centro)',
        },
        {
            'Variable':    'Velocidad del aire',
            'Descripción': 'Velocidad media del flujo de aire que percibe el ocupante',
            'Rango':       '0 – 1.5',
            'Unidad':      'm/s',
            'Conjuntos':   'Calma / Suave / Moderada / Alta',
            'MF usadas':   'Trapezoidal (extremos) + Triangular o Gaussiana (centro)',
        },
        {
            'Variable':    'Actividad metabólica',
            'Descripción': 'Tasa metabólica del ocupante según su nivel de actividad física (ISO 7730)',
            'Rango':       '1 – 4',
            'Unidad':      'MET',
            'Conjuntos':   'Sedentaria / Ligera / Moderada / Intensa',
            'MF usadas':   'Trapezoidal (extremos) + Triangular o Gaussiana (centro)',
        },
        {
            'Variable':    'Confort térmico (PMV)',
            'Descripción': 'Índice de Voto Medio Predicho — percepción térmica promedio (Fanger, ISO 7730)',
            'Rango':       '−3 a +3',
            'Unidad':      'PMV',
            'Conjuntos':   'Muy frío / Frío / Lig.frío / Neutro / Lig.cálido / Cálido / Muy cálido',
            'MF usadas':   'Trapezoidal (extremos) + Triangular (centro) — solo Mamdani',
        },
    ]
