"""
app.py
------
Sistema de Inferencia Difusa para Confort Termico en Edificaciones
Modelos Mamdani y Sugeno | Estandar ISO 7730 / Indice PMV de Fanger

Inteligencia Artificial — Ingenieria de Sistemas
Universidad de la Amazonia

Docente  : Dr. Jesus Emilio Pinto
Autores  : Oscar Torres — Andres Carrillo

Ejecutar:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np

from membership_funcs import get_variable_defs
from rules import (
    generate_all_rules, get_subset_rules,
    rule_to_text, get_rule_names,
    custom_rules_template, parse_custom_rules,
)
from mamdani import mamdani_inference, get_membership_summary
from sugeno  import sugeno_inference, get_linear_params, linear_formula_text
from plots   import (
    plot_membership_functions, plot_output_membership,
    plot_mamdani_result, plot_sugeno_result,
    plot_comparison, plot_input_memberships,
    plot_case_summary,
)
from utils import (
    get_default_config, get_test_cases, get_variable_ranges,
    validate_inputs, pmv_to_color, pmv_to_label,
    format_result_table, get_variable_table,
)

# ─────────────────────────────────────────────
#  Configuracion de pagina
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="Confort Termico — Logica Difusa",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    /* Cabecera institucional */
    .inst-header {
        background: #1a3a5c;
        color: white;
        padding: 14px 22px;
        border-radius: 6px;
        margin-bottom: 18px;
        line-height: 1.6;
    }
    .inst-header h2 { margin: 0 0 4px 0; font-size: 17px; font-weight: 700; }
    .inst-header p  { margin: 0; font-size: 12px; color: #cdd8e3; }

    /* Cuadro de resultado */
    .result-box {
        border: 1px solid #d0d7de;
        border-radius: 6px;
        padding: 14px 18px;
        text-align: center;
        background: #f6f8fa;
        border-left: 5px solid #1a3a5c;
    }
    .result-title { font-size: 12px; color: #57606a; margin-bottom: 4px;
                    text-transform: uppercase; letter-spacing: 0.04em; }
    .result-value { font-size: 28px; font-weight: 700; margin-bottom: 2px; }
    .result-label { font-size: 13px; color: #57606a; }

    /* Indicador de estado */
    .state-bar {
        background: #eaf3fb;
        border-left: 4px solid #1a3a5c;
        padding: 8px 14px;
        border-radius: 0 4px 4px 0;
        font-size: 12px;
        color: #1a3a5c;
        margin-bottom: 10px;
    }
    /* Quitar el top-padding de Streamlit */
    .block-container { padding-top: 1.2rem !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  Estado de sesion
# ─────────────────────────────────────────────

if "config" not in st.session_state:
    st.session_state.config = get_default_config()

if "custom_rules_text" not in st.session_state:
    st.session_state.custom_rules_text = custom_rules_template()

if "sim_inputs" not in st.session_state:
    st.session_state.sim_inputs = {
        "temperatura": 25.0, "humedad": 50.0,
        "velocidad": 0.1,    "actividad": 1.2,
    }

# Resultados de la ultima simulacion libre
if "sim_results" not in st.session_state:
    st.session_state.sim_results = None   # None = nunca ejecutado

# Resultados de los 3 casos predefinidos (siempre computados)
if "cases_results" not in st.session_state:
    st.session_state.cases_results = None

# ─────────────────────────────────────────────
#  Sidebar
# ─────────────────────────────────────────────

with st.sidebar:
    # Cabecera institucional
    st.markdown("""
    <div class="inst-header">
      <h2>Universidad de la Amazonia</h2>
      <p><strong>Programa:</strong> Ingenieria de Sistemas<br>
         <strong>Asignatura:</strong> Inteligencia Artificial<br>
         <strong>Docente:</strong> Dr. Jesus Emilio Pinto<br>
         <strong>Autores:</strong> Oscar Torres — Andres Carrillo</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Configuracion del sistema")

    # Modo
    modo = st.radio(
        "Modo de operacion:",
        options=["Automatico", "Manual"],
        index=0,
        help=(
            "**Automatico**: valores por defecto activos. "
            "Puede modificar cualquier parametro antes de ejecutar.\n\n"
            "**Manual**: configure cada parametro de forma explicita."
        ),
    )
    es_auto = (modo == "Automatico")

    if es_auto:
        st.caption("Configuracion por defecto activa. Puede modificar cualquier opcion.")
        if st.button("Restaurar configuracion por defecto", use_container_width=True):
            st.session_state.config = get_default_config()
            st.rerun()
    else:
        st.caption("Modo experto — configure cada parametro manualmente.")

    st.divider()

    st.markdown("**Funciones de membresia (valores intermedios)**")
    mf_options = {
        "Triangular + Trapezoidal": "trimf_trap",
        "Gaussiana + Trapezoidal":  "gauss_trap",
    }
    mf_label = st.radio(
        "Tipo de funcion:",
        options=list(mf_options.keys()),
        index=0 if st.session_state.config["mf_type"] == "trimf_trap" else 1,
        help=(
            "**Triangular + Trapezoidal**: extremos trapezoidales, intermedios triangulares. "
            "Clasico, interpretable y eficiente.\n\n"
            "**Gaussiana + Trapezoidal**: extremos trapezoidales, intermedios gaussianos. "
            "Mas suave y fiel a la percepcion humana."
        ),
    )
    st.session_state.config["mf_type"] = mf_options[mf_label]

    st.divider()

    st.markdown("**Base de reglas**")
    rule_options = {
        "Todas las reglas (320)":   "all",
        "Subconjunto (39 reglas)":  "subset",
        "Reglas personalizadas":    "custom",
    }
    rule_label = st.radio(
        "Modo de reglas:",
        options=list(rule_options.keys()),
        index=["all", "subset", "custom"].index(st.session_state.config["rule_mode"]),
        help=(
            "**Todas (320)**: cubre todas las combinaciones posibles "
            "(5 temp x 4 hum x 4 vel x 4 act).\n\n"
            "**Subconjunto**: 39 reglas representativas y auditables manualmente.\n\n"
            "**Personalizadas**: defina sus propias reglas en la pestana Reglas."
        ),
    )
    st.session_state.config["rule_mode"] = rule_options[rule_label]

    st.divider()

    st.markdown("**Tipo de salida Sugeno**")
    sug_options = {
        "Constantes":         "constant",
        "Funciones lineales": "linear",
    }
    sug_label = st.radio(
        "Consecuente de las reglas:",
        options=list(sug_options.keys()),
        index=0 if st.session_state.config["sugeno_type"] == "constant" else 1,
        help=(
            "**Constantes**: cada regla produce un valor fijo PMV "
            "{0:-3, 1:-2, 2:-1, 3:0, 4:1, 5:2, 6:3} segun la categoria.\n\n"
            "**Lineales**: el consecuente es una funcion lineal de las entradas "
            "normalizadas, centrada en la constante del nivel."
        ),
    )
    st.session_state.config["sugeno_type"] = sug_options[sug_label]

    st.divider()

    # Ultimo resultado en sidebar
    if st.session_state.sim_results is not None:
        sr = st.session_state.sim_results
        st.markdown("**Ultimo resultado (simulacion libre)**")
        col_s1, col_s2 = st.columns(2)
        col_s1.metric("Mamdani", f"{sr['mamdani']['pmv_crisp']:.3f}",
                      delta=sr['mamdani']['pmv_label'], delta_color="off")
        col_s2.metric("Sugeno",  f"{sr['sugeno']['pmv_crisp']:.3f}",
                      delta=sr['sugeno']['pmv_label'], delta_color="off")
        st.caption(f"Entradas: T={sr['inputs']['temperatura']}°C  "
                   f"H={sr['inputs']['humedad']}%  "
                   f"V={sr['inputs']['velocidad']}m/s  "
                   f"A={sr['inputs']['actividad']}MET")

# ─────────────────────────────────────────────
#  Cargar variables y reglas segun config
# ─────────────────────────────────────────────

cfg      = st.session_state.config
var_defs = get_variable_defs(cfg["mf_type"])

if cfg["rule_mode"] == "all":
    rules = generate_all_rules()
elif cfg["rule_mode"] == "subset":
    rules = get_subset_rules()
else:
    custom_rules, custom_errors = parse_custom_rules(
        st.session_state.custom_rules_text
    )
    rules = custom_rules if custom_rules else get_subset_rules()

rule_names = get_rule_names()
pmv_names  = rule_names["pmv"]

# Pre-computar los 3 casos de prueba (para que Comparacion siempre este lista)
test_cases = get_test_cases()
mam_cases  = [mamdani_inference(c["inputs"], rules, var_defs) for c in test_cases]
sug_cases  = [sugeno_inference(c["inputs"], rules, var_defs, cfg["sugeno_type"]) for c in test_cases]

# ─────────────────────────────────────────────
#  Encabezado principal
# ─────────────────────────────────────────────

st.markdown("""
<div class="inst-header">
  <h2>Modelado del Confort Termico en Edificaciones mediante Sistemas de Inferencia Difusa</h2>
  <p>Mamdani y Sugeno &nbsp;|&nbsp; Estandar ISO 7730 / Indice PMV de Fanger &nbsp;|&nbsp;
  Universidad de la Amazonia &nbsp;|&nbsp; Inteligencia Artificial &nbsp;|&nbsp;
  Docente: Dr. Jesus Emilio Pinto &nbsp;|&nbsp; Autores: Oscar Torres — Andres Carrillo</p>
</div>
""", unsafe_allow_html=True)

# Barra de estado de configuracion activa
n_rules = len(rules)
st.markdown(
    f'<div class="state-bar">Configuracion activa: &nbsp; '
    f'<strong>Funciones de membresia:</strong> {mf_label} &nbsp;|&nbsp; '
    f'<strong>Reglas activas:</strong> {n_rules} '
    f'({rule_label.split("(")[0].strip()}) &nbsp;|&nbsp; '
    f'<strong>Sugeno:</strong> {sug_label}</div>',
    unsafe_allow_html=True,
)

# Indicador dinamico: muestra si hay simulacion activa
if st.session_state.sim_results is not None:
    sr  = st.session_state.sim_results
    inp = sr["inputs"]
    st.info(
        f"Simulacion activa — Entradas: T={inp['temperatura']} C | "
        f"H={inp['humedad']} % | V={inp['velocidad']} m/s | A={inp['actividad']} MET  "
        f"— Mamdani: {sr['mamdani']['pmv_crisp']:.3f} ({sr['mamdani']['pmv_label']})  "
        f"— Sugeno: {sr['sugeno']['pmv_crisp']:.3f} ({sr['sugeno']['pmv_label']})"
    )

# ─────────────────────────────────────────────
#  Pestanas principales
# ─────────────────────────────────────────────

tab_mem, tab_rules, tab_sim, tab_cases, tab_compare, tab_info = st.tabs([
    "Funciones de Membresia",
    "Base de Reglas",
    "Simulacion Libre",
    "Casos de Prueba",
    "Comparacion de Modelos",
    "Descripcion del Sistema",
])

# ══════════════════════════════════════════════
#  TAB 1 — Funciones de Membresia
# ══════════════════════════════════════════════

with tab_mem:
    st.subheader("Funciones de Membresia")

    # Determinar valores a resaltar
    highlight_vals = None
    if st.session_state.sim_results is not None:
        highlight_vals = st.session_state.sim_results["inputs"]
        st.markdown(
            '<div class="state-bar">Las lineas verticales indican los valores de la '
            '<strong>ultima simulacion ejecutada</strong>. Los grados de membresia '
            'activos se anotan sobre cada grafica.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.caption(
            "Las graficas se actualizan automaticamente con los valores de la ultima "
            "simulacion ejecutada. Ejecute una simulacion en la pestana "
            "'Simulacion Libre' para ver los valores destacados."
        )

    st.markdown(
        f"Tipo seleccionado: **{mf_label}** — "
        "Los extremos de cada variable utilizan funcion trapezoidal (abierta por un lado). "
        "Los valores intermedios utilizan la funcion seleccionada en la configuracion."
    )

    st.markdown("#### Variables de entrada")
    fig_in = plot_membership_functions(var_defs, highlight_inputs=highlight_vals)
    st.pyplot(fig_in, use_container_width=True)

    st.markdown("#### Variable de salida — Confort termico PMV (modelo Mamdani)")
    st.caption(
        "La escala PMV de Fanger va de -3 (muy frio) a +3 (muy calido). "
        "El valor 0 representa el confort termico optimo segun la norma ISO 7730. "
        "El modelo Sugeno no utiliza conjuntos de salida: emplea constantes o funciones lineales."
    )
    fig_out = plot_output_membership(var_defs)
    st.pyplot(fig_out, use_container_width=True)

    with st.expander("Justificacion de la eleccion de funciones de membresia"):
        st.markdown("""
        **Funcion trapezoidal en los extremos**

        Las categorias extremas como "Muy frio" o "Muy caluroso" no tienen un limite
        fisico superior o inferior bien definido: una temperatura de 10 C y una de
        5 C son igualmente "frias" para el ocupante. La funcion trapezoidal captura
        esto al mantener la membresia en 1.0 mas alla del punto de transicion.

        **Funcion triangular en los valores intermedios** *(modo Triangular + Trapezoidal)*

        Simple, eficiente y de facil interpretacion para el evaluador. Cada categoria
        intermedia tiene un punto de maxima pertenencia claramente definido (vertice)
        y transiciones lineales hacia las categorias adyacentes.

        **Funcion gaussiana en los valores intermedios** *(modo Gaussiana + Trapezoidal)*

        Mas realista fisiologicamente: la sensacion termica no cambia de forma abrupta
        entre categorias, sino de manera continua y suave. La curva de campana modela
        mejor la naturaleza gradual de la percepcion humana del calor o el frio.

        **Combinacion elegida**

        La norma ISO 7730 no prescribe funciones de membresia especificas, por lo que
        ambas combinaciones son validas. Se ofrecen las dos para comparar su efecto
        sobre los resultados de la inferencia.
        """)

# ══════════════════════════════════════════════
#  TAB 2 — Base de Reglas
# ══════════════════════════════════════════════

with tab_rules:
    st.subheader("Base de Reglas Difusas")

    if cfg["rule_mode"] == "custom":
        st.markdown(
            "Modo activo: **Reglas personalizadas**. "
            "Edite las reglas en el area de texto. Los cambios se aplican al ejecutar la simulacion."
        )

        col_ref = st.columns(5)
        ref_data = [
            ("Temperatura (0-4)", rule_names["temperatura"]),
            ("Humedad (0-3)",     rule_names["humedad"]),
            ("Velocidad (0-3)",   rule_names["velocidad"]),
            ("Actividad (0-3)",   rule_names["actividad"]),
            ("PMV salida (0-6)",  rule_names["pmv"]),
        ]
        for col, (title, names) in zip(col_ref, ref_data):
            with col:
                st.markdown(f"**{title}**")
                for i, n in enumerate(names):
                    st.text(f"  {i} = {n}")

        st.session_state.custom_rules_text = st.text_area(
            "Reglas (formato: temp, hum, vel, act, pmv — una por linea):",
            value=st.session_state.custom_rules_text,
            height=240,
        )
        if custom_errors:
            for e in custom_errors:
                st.error(f"Error: {e}")
        if custom_rules:
            st.success(f"{len(custom_rules)} reglas validas cargadas.")
            df_cust = pd.DataFrame(
                [rule_to_text(r) for r in custom_rules],
                columns=["Regla (SI ... ENTONCES ...)"]
            )
            st.dataframe(df_cust, use_container_width=True)
        else:
            st.warning("Sin reglas validas. Se usa el subconjunto por defecto.")

    else:
        col_ri1, col_ri2 = st.columns([2, 1])
        with col_ri1:
            st.markdown(
                f"Modo activo: **{rule_label}** — "
                f"Total de reglas en el sistema: **{n_rules}**."
            )
        with col_ri2:
            buscar = st.text_input(
                "Filtrar reglas (texto libre):",
                placeholder="ej: Caluroso, Neutro...",
            )

        # Construir DataFrame completo
        all_rule_texts = [rule_to_text(r) for r in rules]
        df_rules = pd.DataFrame(
            {"N": range(1, len(rules) + 1), "Regla (SI ... ENTONCES ...)": all_rule_texts}
        )

        if buscar.strip():
            mask = df_rules["Regla (SI ... ENTONCES ...)"].str.contains(
                buscar.strip(), case=False, na=False
            )
            df_rules = df_rules[mask].reset_index(drop=True)
            st.caption(f"Mostrando {len(df_rules)} de {n_rules} reglas que coinciden con '{buscar}'.")

        st.dataframe(df_rules, use_container_width=True, hide_index=True, height=500)

        with st.expander("Metodo de generacion de las 320 reglas"):
            st.markdown("""
            Las 320 reglas se generan de forma sistematica a partir de la
            **carga termica acumulada**, siguiendo los principios fisicos de la norma ISO 7730:

            ```
            carga = contrib_temperatura + contrib_humedad
                  + contrib_velocidad   + contrib_actividad
            ```

            | Variable    | Conjunto      | Contribucion |
            |-------------|---------------|-------------|
            | Temperatura | Frio          | -2.0        |
            | Temperatura | Fresco        | -1.0        |
            | Temperatura | Neutro        |  0.0        |
            | Temperatura | Calido        | +1.0        |
            | Temperatura | Caluroso      | +2.0        |
            | Humedad     | Seca          | -0.3        |
            | Humedad     | Confortable   |  0.0        |
            | Humedad     | Humeda        | +0.4        |
            | Humedad     | Muy humeda    | +0.8        |
            | Velocidad   | Calma         |  0.0        |
            | Velocidad   | Suave         | -0.3 (enfriamiento) |
            | Velocidad   | Moderada      | -0.7        |
            | Velocidad   | Alta          | -1.2        |
            | Actividad   | Sedentaria    |  0.0        |
            | Actividad   | Ligera        | +0.5        |
            | Actividad   | Moderada      | +1.2        |
            | Actividad   | Intensa       | +2.5        |

            La suma se acota al rango [-3, 3] y se mapea al indice PMV [0-6] correspondiente.
            """)

# ══════════════════════════════════════════════
#  TAB 3 — Simulacion Libre
# ══════════════════════════════════════════════

with tab_sim:
    st.subheader("Simulacion Libre")
    st.markdown(
        "Ajuste los valores de las variables de entrada y ejecute ambos modelos. "
        "Los resultados se actualizaran en todas las pestanas."
    )

    ranges = get_variable_ranges()
    col_sl, col_sr = st.columns([1, 2])

    with col_sl:
        st.markdown("**Valores de entrada**")

        temp_v = st.slider(
            "Temperatura del aire (°C)",
            min_value=float(ranges["temperatura"]["min"]),
            max_value=float(ranges["temperatura"]["max"]),
            value=float(st.session_state.sim_inputs["temperatura"]),
            step=float(ranges["temperatura"]["step"]),
        )
        hum_v = st.slider(
            "Humedad relativa (%)",
            min_value=float(ranges["humedad"]["min"]),
            max_value=float(ranges["humedad"]["max"]),
            value=float(st.session_state.sim_inputs["humedad"]),
            step=float(ranges["humedad"]["step"]),
        )
        vel_v = st.slider(
            "Velocidad del aire (m/s)",
            min_value=float(ranges["velocidad"]["min"]),
            max_value=float(ranges["velocidad"]["max"]),
            value=float(st.session_state.sim_inputs["velocidad"]),
            step=float(ranges["velocidad"]["step"]),
        )
        act_v = st.slider(
            "Actividad metabolica (MET)",
            min_value=float(ranges["actividad"]["min"]),
            max_value=float(ranges["actividad"]["max"]),
            value=float(st.session_state.sim_inputs["actividad"]),
            step=float(ranges["actividad"]["step"]),
        )

        current_inputs = {
            "temperatura": temp_v, "humedad": hum_v,
            "velocidad": vel_v,    "actividad": act_v,
        }
        # Actualizar inputs en sesion (para que Membresias los destaque)
        st.session_state.sim_inputs = current_inputs

        ejecutar = st.button(
            "Ejecutar inferencia Mamdani y Sugeno",
            use_container_width=True,
            type="primary",
        )

        # Vista previa de membresías en tiempo real
        st.markdown("**Vista previa — Grados de membresia actuales**")
        from membership_funcs import fuzzify
        preview_mu = fuzzify(current_inputs, var_defs)
        for var_name, label in [("temperatura","Temperatura"),("humedad","Humedad"),
                                  ("velocidad","Velocidad"),("actividad","Actividad")]:
            activos = {k: round(v, 3) for k, v in preview_mu[var_name].items() if v > 0.001}
            if activos:
                st.caption(f"{label}: " + "  |  ".join(f"{k} = {v}" for k, v in activos.items()))

    with col_sr:
        if ejecutar:
            with st.spinner("Calculando inferencia difusa..."):
                mam_res = mamdani_inference(current_inputs, rules, var_defs)
                sug_res = sugeno_inference(current_inputs, rules, var_defs, cfg["sugeno_type"])

            # Guardar en sesion
            st.session_state.sim_results = {
                "inputs":  current_inputs,
                "mamdani": mam_res,
                "sugeno":  sug_res,
                "config":  dict(cfg),
            }
            st.rerun()  # Recargar para que Membresias y sidebar se actualicen

        if st.session_state.sim_results is not None:
            sr      = st.session_state.sim_results
            mam_res = sr["mamdani"]
            sug_res = sr["sugeno"]
            inp     = sr["inputs"]

            # Si el input cambio pero no se ha ejecutado, mostrar aviso
            if inp != current_inputs:
                st.warning(
                    "Los sliders han cambiado desde la ultima ejecucion. "
                    "Pulse 'Ejecutar' para actualizar los resultados."
                )

            st.markdown("**Resultados de la inferencia**")

            mam_pmv = mam_res["pmv_crisp"]
            sug_pmv = sug_res["pmv_crisp"]
            mc      = pmv_to_color(mam_pmv)
            sc      = pmv_to_color(sug_pmv)
            diff    = abs(mam_pmv - sug_pmv)

            rc1, rc2, rc3 = st.columns(3)
            with rc1:
                st.markdown(f"""
                <div class="result-box" style="border-left-color:{mc}">
                  <div class="result-title">Modelo Mamdani</div>
                  <div class="result-value" style="color:{mc}">{mam_pmv:.4f}</div>
                  <div class="result-label">{mam_res['pmv_label']}</div>
                </div>""", unsafe_allow_html=True)
            with rc2:
                st.markdown(f"""
                <div class="result-box" style="border-left-color:{sc}">
                  <div class="result-title">Modelo Sugeno ({cfg['sugeno_type']})</div>
                  <div class="result-value" style="color:{sc}">{sug_pmv:.4f}</div>
                  <div class="result-label">{sug_res['pmv_label']}</div>
                </div>""", unsafe_allow_html=True)
            with rc3:
                st.markdown(f"""
                <div class="result-box" style="border-left-color:#666">
                  <div class="result-title">Diferencia absoluta</div>
                  <div class="result-value" style="color:#444">|{diff:.4f}|</div>
                  <div class="result-label">{"Misma categoria" if mam_res["pmv_label"]==sug_res["pmv_label"] else "Categorias distintas"}</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("---")

            # Grados de membresia
            st.markdown("**Grados de membresia — valores de entrada**")
            fig_mu = plot_input_memberships(mam_res["memberships"], var_defs)
            st.pyplot(fig_mu, use_container_width=True)

            # Graficas de resultado
            col_g1, col_g2 = st.columns(2)
            with col_g1:
                st.markdown("**Mamdani — Area agregada y centroide**")
                fig_mam = plot_mamdani_result(
                    mam_res["x_output"], mam_res["aggregated"],
                    mam_pmv, mam_res["pmv_label"],
                )
                st.pyplot(fig_mam, use_container_width=True)
            with col_g2:
                st.markdown("**Sugeno — Pesos de categorias activas**")
                fig_sug = plot_sugeno_result(
                    sug_res["active_rules"], sug_pmv,
                    sug_res["pmv_label"], pmv_names,
                )
                st.pyplot(fig_sug, use_container_width=True)

            # Tabla comparativa
            st.markdown("**Tabla comparativa**")
            df_cmp = pd.DataFrame(format_result_table(mam_res, sug_res))
            st.dataframe(df_cmp, use_container_width=True, hide_index=True)

            # Reglas activas
            with st.expander(
                f"Reglas activas — Mamdani: {len(mam_res['active_rules'])} disparadas "
                f"de {n_rules} totales (ordenadas por fuerza de disparo)"
            ):
                t_n = rule_names["temperatura"]
                h_n = rule_names["humedad"]
                v_n = rule_names["velocidad"]
                a_n = rule_names["actividad"]
                rows_act = []
                for rule, strength in sorted(mam_res["active_rules"], key=lambda x: -x[1]):
                    t, h, v, a, pmv = rule
                    rows_act.append({
                        "Temperatura": t_n[t], "Humedad": h_n[h],
                        "Velocidad":   v_n[v], "Actividad": a_n[a],
                        "PMV salida":  pmv_names[pmv],
                        "Fuerza de disparo (min-AND)": round(strength, 5),
                    })
                st.dataframe(pd.DataFrame(rows_act), use_container_width=True, hide_index=True)

            if cfg["sugeno_type"] == "linear":
                with st.expander("Detalle — Funcion lineal del modelo Sugeno"):
                    st.markdown("**Consecuente por categoria PMV:**")
                    st.latex(linear_formula_text())
                    st.markdown(
                        "Donde cada variable esta normalizada a [0, 1] "
                        "segun su rango definido."
                    )
                    df_p = pd.DataFrame(
                        list(get_linear_params().items()),
                        columns=["Variable", "Coeficiente"]
                    )
                    st.dataframe(df_p, use_container_width=True, hide_index=True)

        else:
            st.info(
                "Ajuste los valores de entrada en los controles de la izquierda "
                "y presione 'Ejecutar inferencia' para obtener los resultados."
            )
            # Mostrar funciones de membresia con valores actuales
            st.markdown("**Funciones de membresia — valores actuales de los sliders**")
            fig_prev = plot_membership_functions(var_defs, highlight_inputs=current_inputs)
            st.pyplot(fig_prev, use_container_width=True)

# ══════════════════════════════════════════════
#  TAB 4 — Casos de Prueba
# ══════════════════════════════════════════════

with tab_cases:
    st.subheader("Casos de Prueba Predefinidos")
    st.markdown(
        "Simulacion de los tres escenarios de referencia con ambos modelos. "
        "Se utiliza la configuracion activa del panel lateral."
    )

    # Tarjetas de resumen
    cols_c = st.columns(3)
    for i, (case, mam_r, sug_r) in enumerate(zip(test_cases, mam_cases, sug_cases)):
        with cols_c[i]:
            st.markdown(f"#### {case['nombre']}")
            st.caption(case["descripcion"])
            inp = case["inputs"]
            st.markdown(
                f"| Variable | Valor |\n|---|---|\n"
                f"| Temperatura | {inp['temperatura']} °C |\n"
                f"| Humedad | {inp['humedad']} % |\n"
                f"| Velocidad | {inp['velocidad']} m/s |\n"
                f"| Actividad | {inp['actividad']} MET |"
            )
            mc = pmv_to_color(mam_r["pmv_crisp"])
            sc = pmv_to_color(sug_r["pmv_crisp"])
            d  = abs(mam_r["pmv_crisp"] - sug_r["pmv_crisp"])
            st.markdown(f"""
            <div class="result-box" style="border-left-color:{mc}; margin-bottom:8px">
              <div class="result-title">Mamdani</div>
              <div class="result-value" style="color:{mc}">{mam_r['pmv_crisp']:.4f}</div>
              <div class="result-label">{mam_r['pmv_label']}</div>
            </div>
            <div class="result-box" style="border-left-color:{sc}; margin-bottom:8px">
              <div class="result-title">Sugeno</div>
              <div class="result-value" style="color:{sc}">{sug_r['pmv_crisp']:.4f}</div>
              <div class="result-label">{sug_r['pmv_label']}</div>
            </div>
            <div class="result-box" style="border-left-color:#888">
              <div class="result-title">Diferencia |Delta PMV|</div>
              <div class="result-value" style="color:#444; font-size:20px">{d:.4f}</div>
              <div class="result-label">{"Misma categoria" if mam_r['pmv_label']==sug_r['pmv_label'] else "Categorias distintas"}</div>
            </div>
            """, unsafe_allow_html=True)

    st.divider()
    st.markdown("#### Vista detallada por caso")

    case_sel = st.selectbox(
        "Seleccione el caso para ver el analisis completo:",
        options=[c["nombre"] for c in test_cases],
    )
    ci = [c["nombre"] for c in test_cases].index(case_sel)
    sc_case  = test_cases[ci]
    mam_sel  = mam_cases[ci]
    sug_sel  = sug_cases[ci]

    fig_sum = plot_case_summary(sc_case, mam_sel, sug_sel, var_defs)
    st.pyplot(fig_sum, use_container_width=True)

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        fig_mc = plot_mamdani_result(
            mam_sel["x_output"], mam_sel["aggregated"],
            mam_sel["pmv_crisp"], mam_sel["pmv_label"],
            case_name=sc_case["nombre"],
        )
        st.pyplot(fig_mc, use_container_width=True)
    with col_d2:
        fig_sc = plot_sugeno_result(
            sug_sel["active_rules"], sug_sel["pmv_crisp"],
            sug_sel["pmv_label"], pmv_names,
            case_name=sc_case["nombre"],
        )
        st.pyplot(fig_sc, use_container_width=True)

    with st.expander(f"Reglas activas — {sc_case['nombre']} ({len(mam_sel['active_rules'])} disparadas)"):
        t_n = rule_names["temperatura"]
        h_n = rule_names["humedad"]
        v_n = rule_names["velocidad"]
        a_n = rule_names["actividad"]
        rows_c = []
        for rule, strength in sorted(mam_sel["active_rules"], key=lambda x: -x[1]):
            t, h, v, a, pmv = rule
            rows_c.append({
                "Temperatura": t_n[t], "Humedad": h_n[h],
                "Velocidad":   v_n[v], "Actividad": a_n[a],
                "PMV salida":  pmv_names[pmv],
                "Fuerza (min-AND)": round(strength, 5),
            })
        st.dataframe(pd.DataFrame(rows_c), use_container_width=True, hide_index=True)

    # Boton para cargar caso en Simulacion Libre
    if st.button(f"Cargar '{sc_case['nombre']}' en Simulacion Libre"):
        st.session_state.sim_inputs = dict(sc_case["inputs"])
        st.session_state.sim_results = {
            "inputs":  sc_case["inputs"],
            "mamdani": mam_sel,
            "sugeno":  sug_sel,
            "config":  dict(cfg),
        }
        st.success("Caso cargado. Dirijase a la pestana 'Simulacion Libre' para continuar.")

# ══════════════════════════════════════════════
#  TAB 5 — Comparacion de Modelos
# ══════════════════════════════════════════════

with tab_compare:
    st.subheader("Comparacion de Modelos: Mamdani vs. Sugeno")

    fig_cmp = plot_comparison(test_cases, mam_cases, sug_cases)
    st.pyplot(fig_cmp, use_container_width=True)

    st.divider()
    st.markdown("#### Tabla comparativa — tres casos de prueba")

    rows_cmp = []
    for case, mam_r, sug_r in zip(test_cases, mam_cases, sug_cases):
        rows_cmp.append({
            "Caso":              case["nombre"],
            "PMV Mamdani":       round(mam_r["pmv_crisp"], 4),
            "Categoria Mamdani": mam_r["pmv_label"],
            "PMV Sugeno":        round(sug_r["pmv_crisp"], 4),
            "Categoria Sugeno":  sug_r["pmv_label"],
            "Diferencia |PMV|":  round(abs(mam_r["pmv_crisp"] - sug_r["pmv_crisp"]), 4),
            "Coincidencia":      "Si" if mam_r["pmv_label"] == sug_r["pmv_label"] else "No",
        })
    st.dataframe(pd.DataFrame(rows_cmp), use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("#### Analisis comparativo")

    col_a1, col_a2 = st.columns(2)
    with col_a1:
        with st.expander("Modelo Mamdani — Ventajas y limitaciones", expanded=True):
            st.markdown("""
            **Ventajas**
            - La salida es un conjunto difuso, lo que hace el proceso
              de inferencia transparente e interpretable graficamente.
            - La representacion del area agregada permite visualizar
              la incertidumbre en la estimacion de confort.
            - Coherente con la naturaleza linguistica del fenomeno
              (confort termico como percepcion subjetiva).

            **Limitaciones**
            - Requiere un paso adicional de defuzzificacion (centroide).
            - Computacionalmente mas costoso que Sugeno.
            - La forma del area agregada depende de la eleccion de
              funciones de membresia de la variable de salida.
            """)
    with col_a2:
        with st.expander("Modelo Sugeno — Ventajas y limitaciones", expanded=True):
            st.markdown("""
            **Ventajas**
            - Computacionalmente mas eficiente: no requiere MFs de salida
              ni defuzzificacion compleja (solo media ponderada).
            - Apto para sistemas de control en tiempo real.
            - Facil de combinar con tecnicas de optimizacion numerica.

            **Limitaciones**
            - Los consecuentes numericos o funcionales son menos
              intuitivos para el evaluador no tecnico.
            - En el modo constante, la salida puede presentar saltos
              discretos en zonas de transicion entre categorias.
            - La interpretacion linguistica de la salida se pierde
              parcialmente al trabajar directamente con numeros.
            """)

    with st.expander("Respuestas a las preguntas del informe"):
        st.markdown(f"""
        **Los dos modelos entregan resultados similares?**
        Generalmente si, con diferencias absolutas menores a 0.15 en los tres casos
        de prueba. Las mayores diferencias se observan en los casos con configuracion
        Sugeno lineal.

        **En que casos se observan mayores diferencias?**
        En zonas de transicion entre dos categorias PMV adyacentes, donde el modelo
        Mamdani promedia gradualmente la salida mediante el area agregada, mientras
        que Sugeno realiza una media ponderada directa de las constantes o funciones.

        **Cual modelo fue mas facil de interpretar?**
        Mamdani: la visualizacion del area de inferencia y el proceso grafico de
        defuzzificacion por centroide hace el proceso completamente transparente.

        **Cual modelo fue mas facil de implementar?**
        Sugeno: no requiere definir conjuntos difusos de salida ni calcular el
        centroide de un area; la media ponderada es computacionalmente trivial.

        **Cual es mas adecuado para el fenomeno seleccionado?**
        Mamdani es preferible para el analisis de confort termico porque el fenomeno
        es intrinsecamente linguistico y subjetivo. La representacion difusa de la
        salida refleja mejor la incertidumbre en la percepcion humana del ambiente.
        Sugeno seria preferible si el objetivo fuera integrar el sistema en un
        controlador de HVAC en tiempo real.

        **Que ventajas y limitaciones se encontraron?**
        Resumidas en el cuadro anterior.
        """)

# ══════════════════════════════════════════════
#  TAB 6 — Descripcion del Sistema
# ══════════════════════════════════════════════

with tab_info:
    st.subheader("Descripcion del Sistema")

    st.markdown("#### Identificacion del proyecto")
    st.markdown("""
    | Campo | Detalle |
    |---|---|
    | Universidad | Universidad de la Amazonia |
    | Programa | Ingenieria de Sistemas |
    | Asignatura | Inteligencia Artificial |
    | Docente | Dr. Jesus Emilio Pinto |
    | Autores | Oscar Torres — Andres Carrillo |
    | Fenomeno modelado | Confort termico en edificaciones |
    | Estandar de referencia | ISO 7730:2005 / Indice PMV de Fanger |
    """)

    st.divider()
    st.markdown("#### Definicion de variables")
    df_vars = pd.DataFrame(get_variable_table())
    st.dataframe(df_vars, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("#### Escala PMV de Fanger (ISO 7730)")
    pmv_scale = pd.DataFrame([
        {"PMV": "-3", "Sensacion termica": "Muy frio",     "Interpretacion": "Inaceptable — requiere calefaccion urgente"},
        {"PMV": "-2", "Sensacion termica": "Frio",          "Interpretacion": "Incomodo — calefaccion insuficiente"},
        {"PMV": "-1", "Sensacion termica": "Ligeramente frio", "Interpretacion": "Tolerable — leve disconfort por frio"},
        {"PMV":  "0", "Sensacion termica": "Neutro",        "Interpretacion": "Confort termico optimo"},
        {"PMV": "+1", "Sensacion termica": "Ligeramente calido", "Interpretacion": "Tolerable — leve disconfort por calor"},
        {"PMV": "+2", "Sensacion termica": "Calido",        "Interpretacion": "Incomodo — ventilacion insuficiente"},
        {"PMV": "+3", "Sensacion termica": "Muy calido",    "Interpretacion": "Inaceptable — riesgo de estres termico"},
    ])
    st.dataframe(pmv_scale, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("#### Estructura del proyecto")
    st.code("""
Tercera Entrega/
├── app.py               Interfaz Streamlit (este archivo)
├── mamdani.py           Motor de inferencia Mamdani
│                        Fuzzificacion → Agregacion (max) → Defuzzificacion (centroide)
├── sugeno.py            Motor de inferencia Sugeno
│                        Fuzzificacion → Media ponderada (constante o lineal)
├── membership_funcs.py  Funciones de membresia: trimf, trapmf, gaussmf
├── rules.py             320 reglas completas + 39 subconjunto + parser custom
├── plots.py             Visualizaciones matplotlib
├── utils.py             Casos de prueba, validacion, helpers
└── requirements.txt     numpy, matplotlib, streamlit
    """, language="text")

    st.divider()
    st.markdown("#### Referencias bibliograficas")
    st.markdown("""
    - **ISO 7730:2005** — Ergonomia del ambiente termico. Determinacion analitica e
      interpretacion del bienestar termico mediante el calculo de los indices PMV y PPD.
      Ginebra: International Organization for Standardization.

    - **Fanger, P.O. (1970)** — *Thermal Comfort: Analysis and Applications in
      Environmental Engineering*. Danish Technical Press, Copenhagen.

    - **Mamdani, E.H. (1974)** — Application of fuzzy algorithms for control of
      simple dynamic plant. *Proceedings of the IEE*, 121(12), 1585-1588.

    - **Takagi, T. & Sugeno, M. (1985)** — Fuzzy identification of systems and its
      applications to modeling and control. *IEEE Transactions on Systems, Man, and
      Cybernetics*, 15(1), 116-132.

    - **Zadeh, L.A. (1965)** — Fuzzy sets. *Information and Control*, 8(3), 338-353.
    """)
