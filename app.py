"""
app.py
------
Sistema de Inferencia Difusa para Confort Térmico en Edificaciones
Modelos Mamdani y Sugeno  |  Norma ISO 7730:2005 / Índice PMV de Fanger

Inteligencia Artificial — Ingeniería de Sistemas
Universidad de la Amazonia

Docente : Dr. Jesús Emilio Pinto
Autores : Oscar Torres — Andrés Carrillo

Ejecutar:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np

from membership_funcs import get_variable_defs, INPUT_VARS
from rules import (
    generate_all_rules, get_subset_rules,
    rule_to_text, get_rule_names,
    custom_rules_template, parse_custom_rules,
)
from mamdani  import mamdani_inference, get_membership_summary
from sugeno   import sugeno_inference, get_linear_params, linear_formula_text
from iso7730  import evaluate_comfort, operative_temperature, compute_ppd
from plots    import (
    plot_membership_functions, plot_output_membership,
    plot_mamdani_result, plot_sugeno_result,
    plot_comparison, plot_input_memberships,
    plot_case_summary, plot_fuzzy_vs_analytic,
)
from utils import (
    get_default_config, get_test_cases, get_variable_ranges,
    validate_inputs, pmv_to_color, ppd_to_color, category_color,
    format_result_table, get_variable_table,
)

# ══════════════════════════════════════════════════════════════════
#  Configuración de página
# ══════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Confort Térmico — Lógica Difusa ISO 7730",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .inst-header {
        background: #1a3a5c; color: white;
        padding: 12px 20px; border-radius: 6px;
        margin-bottom: 16px; line-height: 1.6;
    }
    .inst-header h2 { margin: 0 0 3px 0; font-size: 16px; font-weight: 700; }
    .inst-header p  { margin: 0; font-size: 11.5px; color: #cdd8e3; }
    .kpi-box {
        border: 1px solid #d0d7de; border-radius: 6px;
        padding: 12px 14px; text-align: center;
        background: #f6f8fa; border-left: 5px solid #1a3a5c;
    }
    .kpi-title { font-size: 11px; color: #57606a; text-transform: uppercase;
                 letter-spacing: .04em; margin-bottom: 3px; }
    .kpi-value { font-size: 26px; font-weight: 700; margin-bottom: 2px; }
    .kpi-label { font-size: 12px; color: #57606a; }
    .iso-badge {
        display: inline-block; background: #1a3a5c; color: white;
        font-size: 10px; font-weight: 600; padding: 2px 7px;
        border-radius: 10px; margin-left: 4px;
    }
    .state-bar {
        background: #eaf3fb; border-left: 4px solid #1a3a5c;
        padding: 7px 12px; border-radius: 0 4px 4px 0;
        font-size: 11.5px; color: #1a3a5c; margin-bottom: 10px;
    }
    .block-container { padding-top: 1rem !important; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
#  Estado de sesión
# ══════════════════════════════════════════════════════════════════

if "config" not in st.session_state:
    st.session_state.config = get_default_config()
if "custom_rules_text" not in st.session_state:
    st.session_state.custom_rules_text = custom_rules_template()
if "sim_inputs" not in st.session_state:
    st.session_state.sim_inputs = {
        "ta": 22.0, "tr": 22.0, "hr": 50.0,
        "v":   0.1, "met": 1.2, "clo": 1.0,
    }
if "sim_results" not in st.session_state:
    st.session_state.sim_results = None
if "cases_results" not in st.session_state:
    st.session_state.cases_results = None

# ══════════════════════════════════════════════════════════════════
#  Sidebar
# ══════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div class="inst-header">
      <h2>Universidad de la Amazonia</h2>
      <p><strong>Programa:</strong> Ingeniería de Sistemas<br>
         <strong>Asignatura:</strong> Inteligencia Artificial<br>
         <strong>Docente:</strong> Dr. Jesús Emilio Pinto<br>
         <strong>Autores:</strong> Oscar Torres — Andrés Carrillo</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Configuración del sistema")

    # — Funciones de membresía —
    st.markdown("**Funciones de membresía (conjuntos intermedios)**")
    mf_options = {
        "Triangular + Trapezoidal": "trimf_trap",
        "Gaussiana + Trapezoidal":  "gauss_trap",
    }
    mf_label = st.radio(
        "Tipo de función:",
        options=list(mf_options.keys()),
        index=0 if st.session_state.config["mf_type"] == "trimf_trap" else 1,
        help=(
            "**Triangular+Trapezoidal**: clásico, interpretable, eficiente.\n\n"
            "**Gaussiana+Trapezoidal**: más suave, fiel a la percepción humana."
        ),
    )
    st.session_state.config["mf_type"] = mf_options[mf_label]

    st.divider()

    # — Base de reglas —
    st.markdown("**Base de reglas**")
    rule_options = {
        "Todas las reglas (8 000)":  "all",
        "Subconjunto (~60 reglas)":  "subset",
        "Reglas personalizadas":     "custom",
    }
    rule_label = st.radio(
        "Modo de reglas:",
        options=list(rule_options.keys()),
        index=["all", "subset", "custom"].index(st.session_state.config["rule_mode"]),
        help=(
            "**Todas (8 000)**: 5×5×4×4×5×4 reglas validadas con la ecuación "
            "de Fanger (ISO 7730 §4.1).\n\n"
            "**Subconjunto**: ~60 reglas representativas.\n\n"
            "**Personalizadas**: defina sus propias reglas en la pestaña Reglas."
        ),
    )
    st.session_state.config["rule_mode"] = rule_options[rule_label]

    st.divider()

    # — Tipo Sugeno —
    st.markdown("**Salida Sugeno**")
    sug_options = {
        "Constantes (orden 0)":       "constant",
        "Funciones lineales (orden 1)":"linear",
    }
    sug_label = st.radio(
        "Consecuente:",
        options=list(sug_options.keys()),
        index=0 if st.session_state.config["sugeno_type"] == "constant" else 1,
    )
    st.session_state.config["sugeno_type"] = sug_options[sug_label]

    st.divider()

    # — Último resultado —
    if st.session_state.sim_results is not None:
        sr  = st.session_state.sim_results
        inp = sr["inputs"]
        st.markdown("**Último resultado (simulación libre)**")
        c1, c2 = st.columns(2)
        c1.metric("Mamdani", f"{sr['mamdani']['pmv_crisp']:.3f}",
                  delta=sr["mamdani"]["pmv_label"], delta_color="off")
        c2.metric("Sugeno",  f"{sr['sugeno']['pmv_crisp']:.3f}",
                  delta=sr["sugeno"]["pmv_label"], delta_color="off")
        if "iso" in sr:
            c3, c4 = st.columns(2)
            c3.metric("PMV ISO 7730", f"{sr['iso'].pmv:.3f}")
            c4.metric("PPD", f"{sr['iso'].ppd:.1f}%",
                      delta=sr["iso"].category, delta_color="off")

# ══════════════════════════════════════════════════════════════════
#  Carga de variables y reglas
# ══════════════════════════════════════════════════════════════════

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
test_cases = get_test_cases()

# Pre-computar los 4 casos de prueba
mam_cases = [mamdani_inference(c["inputs"], rules, var_defs) for c in test_cases]
sug_cases = [sugeno_inference(c["inputs"], rules, var_defs, cfg["sugeno_type"])
             for c in test_cases]

# ══════════════════════════════════════════════════════════════════
#  Encabezado principal
# ══════════════════════════════════════════════════════════════════

st.markdown("""
<div class="inst-header">
  <h2>Modelado del Confort Térmico en Edificaciones — Sistemas de Inferencia Difusa</h2>
  <p>Mamdani y Sugeno &nbsp;|&nbsp; Norma ISO 7730:2005 / Índice PMV de Fanger &nbsp;|&nbsp;
  Universidad de la Amazonia &nbsp;|&nbsp; Inteligencia Artificial &nbsp;|&nbsp;
  Docente: Dr. Jesús Emilio Pinto &nbsp;|&nbsp; Autores: Oscar Torres — Andrés Carrillo</p>
</div>
""", unsafe_allow_html=True)

n_rules = len(rules)
st.markdown(
    f'<div class="state-bar">'
    f'<strong>Configuración activa:</strong> &nbsp;'
    f'<strong>MF:</strong> {mf_label} &nbsp;|&nbsp; '
    f'<strong>Reglas:</strong> {n_rules} ({rule_label.split("(")[0].strip()}) &nbsp;|&nbsp; '
    f'<strong>Sugeno:</strong> {sug_label.split("(")[0].strip()}'
    f'</div>',
    unsafe_allow_html=True,
)

# ══════════════════════════════════════════════════════════════════
#  Pestañas principales
# ══════════════════════════════════════════════════════════════════

tab_mem, tab_rules, tab_sim, tab_cases, tab_compare, tab_info = st.tabs([
    "📊 Membresía",
    "📋 Reglas",
    "▶ Simulación",
    "🧪 Casos ISO",
    "⚖ Comparación",
    "ℹ Información",
])

# ══════════════════════════════════════════════════════════════════
#  PESTAÑA 1 — Funciones de membresía
# ══════════════════════════════════════════════════════════════════

with tab_mem:
    st.subheader("Funciones de Membresía — 6 Variables ISO 7730:2005")
    st.markdown(
        "Los conjuntos difusos modelan los 6 parámetros fundamentales del índice PMV "
        "(ISO 7730 §4.1). Los extremos usan funciones **trapezoidales** abiertas; "
        "los intermedios usan **triangulares** o **gaussianas** según la configuración."
    )

    with st.spinner("Generando gráficas de membresía..."):
        current_inputs = st.session_state.sim_inputs if st.session_state.sim_results else None
        fig_mf = plot_membership_functions(var_defs, highlight_inputs=current_inputs)
        st.pyplot(fig_mf)

    st.divider()
    st.subheader("Variable de salida — PMV (Tabla 1, ISO 7730:2005)")
    # Extraer PMVs del último resultado de simulación (si existe)
    _sr = st.session_state.get("sim_results")
    _pmv_mam  = _sr["mamdani"]["pmv_crisp"]  if _sr else None
    _pmv_sug  = _sr["sugeno"]["pmv_crisp"]   if _sr else None
    _pmv_iso  = _sr["iso"].pmv               if (_sr and "iso" in _sr) else None
    if _pmv_mam is None:
        st.caption(
            "💡 Ve a la pestaña **Simulación**, ajusta los parámetros y presiona "
            "**Calcular** para ver aquí dónde queda el PMV resultante."
        )
    fig_out = plot_output_membership(
        var_defs,
        pmv_mamdani=_pmv_mam,
        pmv_sugeno=_pmv_sug,
        pmv_analytic=_pmv_iso,
    )
    st.pyplot(fig_out)

    st.divider()
    st.subheader("Tabla descriptiva de variables")
    df_vars = pd.DataFrame(get_variable_table())
    st.dataframe(df_vars, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════
#  PESTAÑA 2 — Base de reglas
# ══════════════════════════════════════════════════════════════════

with tab_rules:
    st.subheader(f"Base de reglas — {n_rules} reglas ({rule_label.split('(')[0].strip()})")

    if cfg["rule_mode"] == "all":
        st.info(
            f"**{n_rules} reglas** (5×5×4×4×5×4) validadas con la ecuación analítica "
            "de Fanger (ISO 7730 §4.1). El consecuente PMV se calcula en el punto "
            "representativo de cada conjunto difuso."
        )
        st.markdown("**Muestra de 20 reglas aleatorias:**")
        sample_idx = np.random.choice(len(rules), size=min(20, len(rules)), replace=False)
        sample_txt = [f"`{i+1}`.  {rule_to_text(rules[i])}" for i in sorted(sample_idx)]
        for line in sample_txt:
            st.markdown(line)

    elif cfg["rule_mode"] == "subset":
        st.info(
            f"**{n_rules} reglas representativas**, diseñadas manualmente para cubrir "
            "todos los rangos PMV con escenarios físicamente significativos. "
            "Alineadas con Tabla A.5 de ISO 7730:2005."
        )
        for i, rule in enumerate(rules, 1):
            st.markdown(f"`{i:02d}`.  {rule_to_text(rule)}")

    else:  # custom
        st.markdown("### Ingrese sus reglas personalizadas")

        # — Leyenda de índices —
        with st.expander("📖 Índices de cada variable (clic para expandir)", expanded=False):
            _leg_cols = st.columns(3)
            _idx_legend = [
                ("ta / tr (temp.)", ["0=Muy fría","1=Fría","2=Neutra","3=Cálida","4=Caliente"]),
                ("hr (humedad)",    ["0=Seca","1=Confortable","2=Húmeda","3=Muy húmeda"]),
                ("v (velocidad)",   ["0=Calma","1=Ligera","2=Moderada","3=Alta"]),
                ("met (actividad)", ["0=Reposo","1=Sedentario","2=Ligero","3=Moderado","4=Intenso"]),
                ("clo (vestimenta)",["0=Muy ligera","1=Ligera","2=Normal","3=Abrigada"]),
                ("pmv (salida)",    ["0=Muy frío","1=Fresco","2=Lig.fresco","3=Neutro",
                                     "4=Lig.caluroso","5=Caluroso","6=Muy caluroso"]),
            ]
            for col_idx, (var_label, entries) in enumerate(_idx_legend):
                with _leg_cols[col_idx % 3]:
                    st.markdown(f"**{var_label}**")
                    for e in entries:
                        st.caption(e)

        st.caption("Formato: `ta, tr, hr, v, met, clo, pmv` — una regla por línea. "
                   "Líneas con `#` son comentarios.")

        with st.form("custom_rules_form"):
            custom_text = st.text_area(
                "Reglas personalizadas:",
                value=st.session_state.custom_rules_text,
                height=280,
                key="custom_rules_area",
            )
            submitted = st.form_submit_button(
                "✅ Aplicar reglas",
                type="primary",
                use_container_width=True,
            )

        if submitted:
            st.session_state.custom_rules_text = custom_text
            st.rerun()

        # Usar siempre el texto guardado en session_state para parsear
        parsed, errors = parse_custom_rules(st.session_state.custom_rules_text)

        if errors:
            for err in errors:
                st.error(err)

        if parsed:
            st.success(f"✓ {len(parsed)} regla(s) válida(s) aplicada(s).")

            # — Tabla visual con categorías —
            _rn = get_rule_names()
            _rows = []
            for i, r in enumerate(parsed, 1):
                ta_i, tr_i, hr_i, v_i, met_i, clo_i, pmv_i = r
                _rows.append({
                    "#":         i,
                    "tₐ":        f"{ta_i} — {_rn['ta'][ta_i]}",
                    "tᵣ":        f"{tr_i} — {_rn['tr'][tr_i]}",
                    "HR":        f"{hr_i} — {_rn['hr'][hr_i]}",
                    "v":         f"{v_i} — {_rn['v'][v_i]}",
                    "M (MET)":   f"{met_i} — {_rn['met'][met_i]}",
                    "clo":       f"{clo_i} — {_rn['clo'][clo_i]}",
                    "→ PMV":     f"{pmv_i} — {_rn['pmv'][pmv_i]}",
                })
            _df_custom = pd.DataFrame(_rows)

            # Color-coding de la columna PMV
            _pmv_bg = {
                "0 — Muy frío":      "#bbdefb",
                "1 — Fresco":        "#b3e5fc",
                "2 — Lig.fresco":    "#b2ebf2",
                "3 — Neutro":        "#c8e6c9",
                "4 — Lig.caluroso":  "#fff9c4",
                "5 — Caluroso":      "#ffe0b2",
                "6 — Muy caluroso":  "#ffcdd2",
            }

            def _style_pmv(val):
                return f"background-color: {_pmv_bg.get(val, 'white')}; font-weight: bold;"

            styled = (
                _df_custom.style
                .map(_style_pmv, subset=["→ PMV"])
                .set_properties(**{"font-size": "12px"})
            )
            st.dataframe(styled, use_container_width=True, hide_index=True)
        elif not errors:
            st.warning("No se encontraron reglas válidas. Revisa el formato.")

    # — Estadísticas de la base de reglas —
    st.divider()
    st.markdown("**Distribución de la base de reglas por categoría PMV**")
    pmv_counts = {name: 0 for name in pmv_names}
    for rule in rules:
        pmv_counts[pmv_names[rule[6]]] += 1

    df_dist = pd.DataFrame(
        [(k, v, f"{v/len(rules)*100:.1f}%") for k, v in pmv_counts.items()],
        columns=["Categoría PMV", "Nº reglas", "%"],
    )
    st.dataframe(df_dist, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════
#  PESTAÑA 3 — Simulación libre
# ══════════════════════════════════════════════════════════════════

with tab_sim:
    st.subheader("Simulación libre — Ingrese los 6 parámetros ISO 7730")

    var_ranges = get_variable_ranges()

    # — Controles de entrada en 2 columnas —
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Variables ambientales**")
        ta = st.slider(
            "Temperatura del aire tₐ (°C)",
            min_value=var_ranges["ta"]["min"],
            max_value=var_ranges["ta"]["max"],
            value=float(st.session_state.sim_inputs["ta"]),
            step=var_ranges["ta"]["step"],
            help="ISO 7730 §4.1: rango válido 10–30 °C",
        )
        tr = st.slider(
            "Temperatura radiante media tᵣ (°C)",
            min_value=var_ranges["tr"]["min"],
            max_value=var_ranges["tr"]["max"],
            value=float(st.session_state.sim_inputs["tr"]),
            step=var_ranges["tr"]["step"],
            help="ISO 7730 §4.1: influye igual que tₐ en el PMV",
        )
        hr = st.slider(
            "Humedad relativa HR (%)",
            min_value=var_ranges["hr"]["min"],
            max_value=var_ranges["hr"]["max"],
            value=float(st.session_state.sim_inputs["hr"]),
            step=var_ranges["hr"]["step"],
            help="Proxy de la presión de vapor pₐ (ISO 7730 Anexo F)",
        )
        v = st.slider(
            "Velocidad del aire v (m/s)",
            min_value=var_ranges["v"]["min"],
            max_value=var_ranges["v"]["max"],
            value=float(st.session_state.sim_inputs["v"]),
            step=var_ranges["v"]["step"],
            help="ISO 7730 §4.1: rango válido 0–1 m/s",
        )

    with col2:
        st.markdown("**Variables del ocupante**")
        met = st.slider(
            "Tasa metabólica M (MET)",
            min_value=var_ranges["met"]["min"],
            max_value=var_ranges["met"]["max"],
            value=float(st.session_state.sim_inputs["met"]),
            step=var_ranges["met"]["step"],
            help="ISO 7730 Tabla B.1: 0.8=reposo, 1.2=oficina, 2=ligero, 3.5=deporte",
        )
        clo = st.slider(
            "Aislamiento de la ropa clo",
            min_value=var_ranges["clo"]["min"],
            max_value=var_ranges["clo"]["max"],
            value=float(st.session_state.sim_inputs["clo"]),
            step=var_ranges["clo"]["step"],
            help="ISO 7730 Tabla C.1: 0.5=verano, 1.0=invierno, 1.5=muy abrigado",
        )

        st.markdown("---")
        to_val = operative_temperature(ta, tr, v)
        st.info(
            f"**Temperatura operativa tₒ ≈ {to_val:.1f} °C**  \n"
            f"*(media de tₐ y tᵣ ponderada por coeficientes de conv./rad.)*"
        )

        # Advertencias de rango
        valid, w_msgs = validate_inputs(
            {"ta": ta, "tr": tr, "hr": hr, "v": v, "met": met, "clo": clo}
        )
        if not valid:
            for msg in w_msgs:
                st.warning(msg)

    # — Botón de simulación —
    if st.button("▶ Ejecutar simulación", type="primary", use_container_width=True):
        inputs = {"ta": ta, "tr": tr, "hr": hr, "v": v, "met": met, "clo": clo}
        st.session_state.sim_inputs = inputs

        with st.spinner("Ejecutando inferencia..."):
            mam_res = mamdani_inference(inputs, rules, var_defs)
            sug_res = sugeno_inference(inputs, rules, var_defs, cfg["sugeno_type"])
            iso_res = evaluate_comfort(ta, tr, v, hr, met, clo)

        st.session_state.sim_results = {
            "inputs":  inputs,
            "mamdani": mam_res,
            "sugeno":  sug_res,
            "iso":     iso_res,
        }
        st.rerun()

    # — Resultados de la última simulación —
    if st.session_state.sim_results is not None:
        sr  = st.session_state.sim_results
        mam = sr["mamdani"]
        sug = sr["sugeno"]
        iso = sr["iso"]

        st.divider()
        st.subheader("Resultados de la simulación")

        # KPIs principales en 5 columnas
        k1, k2, k3, k4, k5 = st.columns(5)

        color_mam = pmv_to_color(mam["pmv_crisp"])
        color_sug = pmv_to_color(sug["pmv_crisp"])
        color_iso = pmv_to_color(iso.pmv)
        color_ppd = ppd_to_color(iso.ppd)
        color_cat = category_color(iso.category)

        k1.markdown(f"""
        <div class="kpi-box" style="border-left-color: {color_mam}">
          <div class="kpi-title">Mamdani (difuso)</div>
          <div class="kpi-value" style="color:{color_mam}">{mam["pmv_crisp"]:.3f}</div>
          <div class="kpi-label">{mam["pmv_label"]}</div>
        </div>""", unsafe_allow_html=True)

        k2.markdown(f"""
        <div class="kpi-box" style="border-left-color: {color_sug}">
          <div class="kpi-title">Sugeno (difuso)</div>
          <div class="kpi-value" style="color:{color_sug}">{sug["pmv_crisp"]:.3f}</div>
          <div class="kpi-label">{sug["pmv_label"]}</div>
        </div>""", unsafe_allow_html=True)

        k3.markdown(f"""
        <div class="kpi-box" style="border-left-color: {color_iso}">
          <div class="kpi-title">PMV Analítico ISO 7730</div>
          <div class="kpi-value" style="color:{color_iso}">{iso.pmv:.3f}</div>
          <div class="kpi-label">{iso.pmv_label}</div>
        </div>""", unsafe_allow_html=True)

        k4.markdown(f"""
        <div class="kpi-box" style="border-left-color: {color_ppd}">
          <div class="kpi-title">PPD Analítico</div>
          <div class="kpi-value" style="color:{color_ppd}">{iso.ppd:.1f}%</div>
          <div class="kpi-label">% insatisfechos</div>
        </div>""", unsafe_allow_html=True)

        k5.markdown(f"""
        <div class="kpi-box" style="border-left-color: {color_cat}">
          <div class="kpi-title">Categoría ISO 7730</div>
          <div class="kpi-value" style="color:{color_cat}">Cat. {iso.category}</div>
          <div class="kpi-label">Tabla A.1</div>
        </div>""", unsafe_allow_html=True)

        # Advertencias ISO 7730
        if iso.warnings:
            st.divider()
            for w in iso.warnings:
                st.warning(w)

        # Errores de Mamdani vs Analítico
        st.divider()
        err_mam = abs(mam["pmv_crisp"] - iso.pmv)
        err_sug = abs(sug["pmv_crisp"] - iso.pmv)
        st.markdown(
            f"**Error de aproximación difusa:**  "
            f"Mamdani vs ISO 7730 = **{err_mam:.3f}** &nbsp;|&nbsp; "
            f"Sugeno vs ISO 7730 = **{err_sug:.3f}**"
        )

        # Tabla comparativa
        df_cmp = pd.DataFrame(format_result_table(mam, sug))
        st.dataframe(df_cmp, use_container_width=True, hide_index=True)

        # Gráficas
        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("**Área agregada Mamdani**")
            fig_mam = plot_mamdani_result(
                mam["x_output"], mam["aggregated"],
                mam["pmv_crisp"], mam["pmv_label"],
            )
            st.pyplot(fig_mam)

        with col_r:
            st.markdown("**Distribución Sugeno**")
            fig_sug = plot_sugeno_result(
                sug["active_rules"], sug["pmv_crisp"],
                sug["pmv_label"], pmv_names,
            )
            st.pyplot(fig_sug)

        # Membresías de entrada
        st.divider()
        st.subheader("Grados de membresía de las entradas")
        fig_mem = plot_input_memberships(mam["memberships"], var_defs)
        st.pyplot(fig_mem)

        # Tabla de membresías
        df_mem = pd.DataFrame(get_membership_summary(mam["memberships"]))
        if not df_mem.empty:
            st.dataframe(df_mem, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════
#  PESTAÑA 4 — Casos de prueba ISO 7730
# ══════════════════════════════════════════════════════════════════

with tab_cases:
    st.subheader("Casos de Prueba — Escenarios ISO 7730:2005")
    st.markdown(
        "Los 4 casos de prueba están diseñados según los escenarios de la "
        "**Tabla A.5 de ISO 7730:2005** (tipos de edificios y épocas del año)."
    )

    for i, (case, mam_r, sug_r) in enumerate(
        zip(test_cases, mam_cases, sug_cases)
    ):
        with st.expander(f"**{case['nombre']}** — {case['iso_ref']}", expanded=(i == 3)):
            st.markdown(f"*{case['descripcion']}*")

            # Tabla de entradas
            inp_df = pd.DataFrame([
                {"Parámetro":                  "tₐ  — Temperatura del aire",
                 "Valor":  f"{case['inputs']['ta']} °C"},
                {"Parámetro":                  "tᵣ  — Temperatura radiante",
                 "Valor":  f"{case['inputs']['tr']} °C"},
                {"Parámetro":                  "HR  — Humedad relativa",
                 "Valor":  f"{case['inputs']['hr']} %"},
                {"Parámetro":                  "v   — Velocidad del aire",
                 "Valor":  f"{case['inputs']['v']} m/s"},
                {"Parámetro":                  "M   — Tasa metabólica",
                 "Valor":  f"{case['inputs']['met']} MET"},
                {"Parámetro":                  "clo — Aislamiento de ropa",
                 "Valor":  f"{case['inputs']['clo']} clo"},
            ])
            st.dataframe(inp_df, use_container_width=True, hide_index=True)

            # KPIs del caso
            c1, c2, c3, c4, c5 = st.columns(5)
            pmv_an = case["pmv_analitico"]
            ppd_an = case["ppd_analitico"]
            cat_an = case["categoria_iso"]

            c1.metric("PMV Mamdani", f"{mam_r['pmv_crisp']:.3f}",
                      delta=mam_r["pmv_label"], delta_color="off")
            c2.metric("PMV Sugeno",  f"{sug_r['pmv_crisp']:.3f}",
                      delta=sug_r["pmv_label"], delta_color="off")
            c3.metric("PMV ISO 7730 (analítico)", f"{pmv_an:.3f}",
                      delta=case["pmv_esperado_label"], delta_color="off")
            c4.metric("PPD analítico", f"{ppd_an:.1f} %")
            c5.metric("Categoría ISO", f"Cat. {cat_an}")

            # Errores de aproximación
            err_m = abs(mam_r["pmv_crisp"] - pmv_an)
            err_s = abs(sug_r["pmv_crisp"] - pmv_an)
            st.caption(
                f"Error Mamdani: **{err_m:.3f}** PMV &nbsp;|&nbsp; "
                f"Error Sugeno: **{err_s:.3f}** PMV"
            )

            # Gráfica compacta
            fig_cs = plot_case_summary(case, mam_r, sug_r, var_defs)
            st.pyplot(fig_cs)

# ══════════════════════════════════════════════════════════════════
#  PESTAÑA 5 — Comparación Mamdani vs Sugeno vs PMV Analítico
# ══════════════════════════════════════════════════════════════════

with tab_compare:
    st.subheader("Comparación: Mamdani vs Sugeno vs PMV Analítico ISO 7730")

    analytic_pmvs = [c["pmv_analitico"] for c in test_cases]
    fig_cmp = plot_comparison(
        test_cases, mam_cases, sug_cases, analytic_pmvs
    )
    st.pyplot(fig_cmp)

    # Scatter PMV difuso vs analítico
    st.divider()
    st.subheader("Validación: PMV difuso vs PMV analítico")
    fig_scatter = plot_fuzzy_vs_analytic(
        analytic_pmvs,
        [r["pmv_crisp"] for r in mam_cases],
        [r["pmv_crisp"] for r in sug_cases],
        [c["nombre"] for c in test_cases],
    )
    st.pyplot(fig_scatter)

    # Tabla detallada
    st.divider()
    st.subheader("Tabla comparativa detallada")
    rows = []
    for case, mam_r, sug_r in zip(test_cases, mam_cases, sug_cases):
        pmv_an = case["pmv_analitico"]
        rows.append({
            "Caso":              case["nombre"],
            "PMV Mamdani":       round(mam_r["pmv_crisp"], 3),
            "PMV Sugeno":        round(sug_r["pmv_crisp"], 3),
            "PMV ISO 7730":      round(pmv_an, 3),
            "Error Mamdani":     round(abs(mam_r["pmv_crisp"] - pmv_an), 3),
            "Error Sugeno":      round(abs(sug_r["pmv_crisp"] - pmv_an), 3),
            "PPD ISO":           round(case["ppd_analitico"], 1),
            "Categoría ISO":     case["categoria_iso"],
            "Label Mamdani":     mam_r["pmv_label"],
            "Label Sugeno":      sug_r["pmv_label"],
        })
    df_det = pd.DataFrame(rows)
    st.dataframe(df_det, use_container_width=True, hide_index=True)

    # Análisis comparativo narrativo
    st.divider()
    st.subheader("Análisis comparativo")
    avg_err_m = np.mean([r["Error Mamdani"] for r in rows])
    avg_err_s = np.mean([r["Error Sugeno"]  for r in rows])
    max_diff  = max(abs(r["PMV Mamdani"] - r["PMV Sugeno"]) for r in rows)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Mamdani**")
        st.markdown(
            f"- Error medio vs ISO 7730: **{avg_err_m:.3f} PMV**\n"
            "- Defuzzificación: centroide (COG)\n"
            "- Salida: área difusa continua\n"
            "- Más interpretable gráficamente\n"
            "- Mayor coste computacional (500 puntos de integración)"
        )
    with col_b:
        st.markdown("**Sugeno**")
        st.markdown(
            f"- Error medio vs ISO 7730: **{avg_err_s:.3f} PMV**\n"
            "- Defuzzificación: media ponderada\n"
            "- Salida: constantes o funciones lineales\n"
            "- Más eficiente computacionalmente\n"
            "- Más adecuado para integración en sistemas de control"
        )

    st.markdown(
        f"**Diferencia máxima Mamdani↔Sugeno: {max_diff:.3f} PMV** "
        f"({'dentro de ±0.3 (aceptable)' if max_diff < 0.3 else 'mayor a ±0.3 (revisar reglas)'})"
    )

# ══════════════════════════════════════════════════════════════════
#  PESTAÑA 6 — Información técnica
# ══════════════════════════════════════════════════════════════════

with tab_info:
    st.subheader("Marco teórico y normativo")

    tab_a, tab_b, tab_c = st.tabs(["ISO 7730:2005", "Lógica Difusa", "Modelo Sugeno lineal"])

    with tab_a:
        st.markdown("""
### Norma ISO 7730:2005 — Índice PMV de Fanger

La norma **ISO 7730:2005** (UNE-EN ISO 7730:2006) especifica métodos para la
evaluación analítica del bienestar térmico en ambientes moderados mediante los
índices **PMV** (Predicted Mean Vote) y **PPD** (Predicted Percentage Dissatisfied).

#### 6 parámetros fundamentales (§4.1)

| Parámetro | Símbolo | Rango válido |
|-----------|---------|--------------|
| Temperatura del aire | tₐ | 10–30 °C |
| Temperatura radiante media | tᵣ | 10–40 °C |
| Velocidad relativa del aire | vₐᵣ | 0–1 m/s |
| Presión de vapor de agua | pₐ | 0–2700 Pa |
| Tasa metabólica | M | 46–232 W/m² (0.8–4 MET) |
| Aislamiento de la ropa | Iₗₗ | 0–0.31 m²K/W (0–2 clo) |

#### Escala PMV (Tabla 1)

| PMV | Sensación |
|-----|-----------|
| +3 | Muy caluroso |
| +2 | Caluroso |
| +1 | Ligeramente caluroso |
| 0 | Neutro |
| −1 | Ligeramente fresco |
| −2 | Fresco |
| −3 | Frío |

#### Categorías de bienestar (Tabla A.1)

| Categoría | PMV | PPD |
|-----------|-----|-----|
| **A** | −0.2 a +0.2 | < 6 % |
| **B** | −0.5 a +0.5 | < 10 % |
| **C** | −0.7 a +0.7 | < 15 % |

#### Temperatura operativa tₒ
tₒ ≈ (tₐ + tᵣ) / 2  para velocidades < 0.2 m/s  (primera aproximación)
        """)

    with tab_b:
        st.markdown("""
### Sistema de Inferencia Difusa para Confort Térmico

#### Mamdani (1975)
Sistema difuso de tipo Mamdani con **6 entradas**, **1 salida difusa** y proceso:

1. **Fuzzificación**: μᵢ(xᵢ) para cada variable de entrada
2. **Evaluación**: fuerza de disparo = min(μ_ta, μ_tr, μ_hr, μ_v, μ_met, μ_clo)
3. **Implicación**: recorte de la MF de salida al nivel de disparo
4. **Agregación**: unión máxima de todos los recortes
5. **Defuzzificación**: centroide (COG) = Σ(x·μ(x)) / Σ(μ(x))

#### Sugeno (1985)
Sistema difuso con consecuentes numéricos:
- **Orden 0**: salida = constante {−3,−2,−1, 0,+1,+2,+3}
- **Orden 1**: salida = constante + ajuste lineal (coef. derivados de ISO 7730)
- **Defuzzificación**: media ponderada = Σ(wᵢ·fᵢ) / Σ(wᵢ)

#### Reglas (8 000 en modo completo)
Las 8 000 reglas se generan evaluando la ecuación de Fanger en el punto
representativo de cada combinación de conjuntos difusos. Esto garantiza coherencia
física con la norma ISO 7730.
        """)

    with tab_c:
        st.markdown("### Modelo lineal Sugeno — coeficientes y justificación")
        st.latex(linear_formula_text())
        st.markdown("**Coeficientes y referencias:**")
        df_lp = pd.DataFrame(
            [(k, v) for k, v in get_linear_params().items()],
            columns=["Variable", "Coeficiente / Justificación"],
        )
        st.dataframe(df_lp, use_container_width=True, hide_index=True)
        st.markdown(
            "Los coeficientes aproximan las **derivadas parciales ∂PMV/∂xᵢ** de la "
            "ecuación de Fanger en la zona neutra (PMV ≈ 0), escaladas al rango de "
            "cada variable según ISO 7730 §4.1."
        )
