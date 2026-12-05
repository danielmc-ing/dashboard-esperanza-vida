"""
Dashboard interactivo: esperanza de vida en el mundo (2000-2015)
================================================================
Tarea 4 - Programación para el análisis de datos (UNAD, código 203008069)
Estudiante: Daniel Esteven Cano Melo - Grupo 47

Este dashboard NO es un análisis nuevo: es la versión interactiva y para
público no técnico del EDA de la Tarea 3 (dataset "Life Expectancy (WHO)",
Kaggle; datos de la OMS y del Banco Mundial).

Estructura de la aplicación
---------------------------
0. Configuración, constantes y carga de datos (con caché)
1. Funciones auxiliares (formato, filtros, estadística y gráficos)
2. Sidebar con filtros interactivos
3. Sección "Exploración de datos"   (métricas + tabla filtrable)
4. Sección "Visualizaciones"        (4 gráficos que se actualizan con los filtros)
5. Sección "Validación estadística" (prueba t de la Tarea 3, en lenguaje claro)
6. Sección "Hallazgos"              (narrativa para público no técnico)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy import stats

# ---------------------------------------------------------------------------
# 0. CONFIGURACIÓN Y CONSTANTES
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Esperanza de vida en el mundo",
    page_icon="🌍",
    layout="wide",
)

# Ruta relativa al archivo app.py: funciona igual en local y en Streamlit Cloud
RUTA_DATOS = Path(__file__).parent / "Life_Expectancy_Data.csv"

# Nombres en lenguaje cotidiano para la audiencia no técnica
NOMBRES_GRUPO = {"Developed": "Desarrollado", "Developing": "En desarrollo"}
COLORES_GRUPO = {"Desarrollado": "#2a9d8f", "En desarrollo": "#e76f51"}
ORDEN_NIVEL = ["Baja", "Media", "Alta"]

# Variable que el usuario puede resumir en las métricas (nombre amigable -> columna)
VARIABLES_RESUMEN = {
    "Esperanza de vida (años)": "Life expectancy",
    "Años de escolaridad": "Schooling",
    "Mortalidad adulta (muertes por cada 1.000 adultos)": "Adult Mortality",
    "PIB por habitante (USD)": "GDP",
}

# Límites del filtro de escolaridad (el máximo del dataset es 20,7 años)
ESCOLARIDAD_MIN, ESCOLARIDAD_MAX = 0.0, 21.0

sns.set_theme(style="whitegrid")


# ---------------------------------------------------------------------------
# 0. CARGA DE DATOS
# ---------------------------------------------------------------------------
@st.cache_data
def cargar_datos():
    """Lee el CSV, limpia los nombres de columna y crea las columnas de apoyo.

    - Los nombres originales traen espacios al inicio, al final y dobles
      (p. ej. ' BMI '), por eso se limpian con strip() y una expresión regular.
    - 'Nivel de esperanza de vida' replica la categorización de la Tarea 3:
      cortes en el primer y el tercer cuartil de la esperanza de vida.
    """
    df = pd.read_csv(RUTA_DATOS)
    df.columns = df.columns.str.strip().str.replace(r"\s+", " ", regex=True)
    df["Grupo"] = df["Status"].map(NOMBRES_GRUPO)

    q1, q3 = df["Life expectancy"].quantile([0.25, 0.75])
    df["Nivel"] = pd.cut(
        df["Life expectancy"],
        bins=[-np.inf, q1, q3, np.inf],
        labels=ORDEN_NIVEL,
    )
    return df, q1, q3


# ---------------------------------------------------------------------------
# 1. FUNCIONES AUXILIARES
# ---------------------------------------------------------------------------
def fmt(valor, decimales=1):
    """Formatea un número con coma decimal y punto de miles (estilo español)."""
    if pd.isna(valor):
        return "—"
    texto = f"{valor:,.{decimales}f}"
    return texto.replace(",", "X").replace(".", ",").replace("X", ".")


def aplicar_filtros(df, grupo, anios, escolaridad):
    """Devuelve el subconjunto de df que cumple los filtros del sidebar."""
    mascara = df["Year"].between(anios[0], anios[1])
    if grupo != "Todos":
        mascara &= df["Grupo"] == grupo
    # Si el slider está en su rango completo no se filtra, para no perder los
    # registros con escolaridad faltante (163 en el dataset).
    if escolaridad != (ESCOLARIDAD_MIN, ESCOLARIDAD_MAX):
        mascara &= df["Schooling"].between(escolaridad[0], escolaridad[1])
    return df[mascara]


def comparar_grupos(df):
    """Prueba t de Welch: esperanza de vida 'En desarrollo' vs 'Desarrollado'.

    Es la misma prueba de la Tarea 3 (Parte 1.5). Devuelve None si alguno de
    los dos grupos tiene menos de 2 datos.
    """
    en_desarrollo = df.loc[df["Grupo"] == "En desarrollo", "Life expectancy"].dropna()
    desarrollado = df.loc[df["Grupo"] == "Desarrollado", "Life expectancy"].dropna()
    if len(en_desarrollo) < 2 or len(desarrollado) < 2:
        return None
    resultado = stats.ttest_ind(en_desarrollo, desarrollado, equal_var=False)
    return {
        "t": resultado.statistic,
        "p": resultado.pvalue,
        "media_desarrollo": en_desarrollo.mean(),
        "media_desarrollado": desarrollado.mean(),
        "diferencia": desarrollado.mean() - en_desarrollo.mean(),
        "n_desarrollo": len(en_desarrollo),
        "n_desarrollado": len(desarrollado),
    }


def mostrar(fig):
    """Dibuja una figura en Streamlit y libera su memoria."""
    st.pyplot(fig)
    plt.close(fig)


# ---- Gráficos (los de la Tarea 3, Parte 3, con títulos en lenguaje cotidiano) ----
def grafico_tendencia(df):
    """Línea: esperanza de vida promedio por año y tipo de país (Tarea 3, 1.6)."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.lineplot(
        data=df, x="Year", y="Life expectancy", hue="Grupo",
        palette=COLORES_GRUPO, estimator="mean", errorbar=None,
        marker="o", linewidth=2, ax=ax,
    )
    ax.set_title("¿Cuántos años vive la gente en promedio, año tras año?")
    ax.set_xlabel("Año")
    ax.set_ylabel("Esperanza de vida promedio (años)")
    ax.legend(title="Tipo de país")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def grafico_dispersion(df):
    """Dispersión: escolaridad vs esperanza de vida (Tarea 3, gráfico 4)."""
    datos = df.dropna(subset=["Schooling", "Life expectancy"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.scatterplot(
        data=datos, x="Schooling", y="Life expectancy", hue="Grupo",
        palette=COLORES_GRUPO, alpha=0.55, s=25, ax=ax,
    )
    # La línea de tendencia solo tiene sentido con 3 o más puntos
    if len(datos) >= 3:
        sns.regplot(
            data=datos, x="Schooling", y="Life expectancy", scatter=False,
            color="black", line_kws={"linewidth": 1.5}, ax=ax,
        )
    ax.set_title("¿Los países donde se estudia más viven más años?")
    ax.set_xlabel("Años de escuela (promedio del país)")
    ax.set_ylabel("Esperanza de vida (años)")
    ax.legend(title="Tipo de país")
    fig.tight_layout()
    return fig


def grafico_caja(df):
    """Caja: mortalidad adulta por tipo de país (Tarea 3, gráfico 2)."""
    datos = df.dropna(subset=["Adult Mortality"])
    orden = [g for g in ["Desarrollado", "En desarrollo"] if g in set(datos["Grupo"])]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.boxplot(
        data=datos, x="Grupo", y="Adult Mortality", order=orden,
        hue="Grupo", palette=COLORES_GRUPO, legend=False, ax=ax,
    )
    ax.set_title("¿Cuántos adultos mueren según el tipo de país?")
    ax.set_xlabel("Tipo de país")
    ax.set_ylabel("Muertes de adultos por cada 1.000 adultos")
    fig.tight_layout()
    return fig


def grafico_violin(df):
    """Violín: escolaridad según nivel de esperanza de vida (Tarea 3, gráfico 5)."""
    datos = df.dropna(subset=["Schooling", "Nivel"])
    orden = [n for n in ORDEN_NIVEL if n in set(datos["Nivel"].astype(str))]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.violinplot(
        data=datos, x="Nivel", y="Schooling", order=orden, hue="Nivel",
        hue_order=orden, palette="Blues", inner="quartile", cut=0,
        legend=False, ax=ax,
    )
    ax.set_title("Años de escuela según cuánto vive la gente")
    ax.set_xlabel("Nivel de esperanza de vida del país")
    ax.set_ylabel("Años de escuela")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# CARGA INICIAL
# ---------------------------------------------------------------------------
df_completo, Q1, Q3 = cargar_datos()

# ---------------------------------------------------------------------------
# 2. SIDEBAR: FILTROS INTERACTIVOS
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Filtros")
    st.caption("Cambia los filtros y todo el tablero se actualiza.")

    # Filtro categórico (selectbox)
    grupo_sel = st.selectbox(
        "Tipo de país",
        ["Todos", "Desarrollado", "En desarrollo"],
        help="La OMS clasifica a cada país como desarrollado o en desarrollo.",
    )
    # Filtros numéricos (slider)
    anios_sel = st.slider(
        "Años analizados",
        min_value=int(df_completo["Year"].min()),
        max_value=int(df_completo["Year"].max()),
        value=(int(df_completo["Year"].min()), int(df_completo["Year"].max())),
    )
    escolaridad_sel = st.slider(
        "Años de escuela (promedio del país)",
        min_value=ESCOLARIDAD_MIN,
        max_value=ESCOLARIDAD_MAX,
        value=(ESCOLARIDAD_MIN, ESCOLARIDAD_MAX),
        step=0.5,
    )
    # Variable que se resume en las métricas de la sección 1
    variable_nombre = st.selectbox("Variable a resumir", list(VARIABLES_RESUMEN))
    variable_col = VARIABLES_RESUMEN[variable_nombre]

df = aplicar_filtros(df_completo, grupo_sel, anios_sel, escolaridad_sel)

# ---------------------------------------------------------------------------
# ENCABEZADO
# ---------------------------------------------------------------------------
st.title("🌍 ¿Cuántos años vive la gente? Esperanza de vida en el mundo (2000-2015)")
st.markdown(
    "Análisis del conjunto de datos **Life Expectancy (WHO)**: 193 países, "
    "un registro por país y año, con datos de salud de la Organización Mundial "
    "de la Salud y datos económicos del Banco Mundial."
)

# Si los filtros no dejan ningún dato, se avisa y se detiene la app
if df.empty:
    st.warning("Los filtros actuales no dejan ningún dato. Amplía los rangos del menú lateral.")
    st.stop()

# ---------------------------------------------------------------------------
# 3. EXPLORACIÓN DE DATOS
# ---------------------------------------------------------------------------
st.header("1. Exploración de datos")

serie = df[variable_col].dropna()
col1, col2, col3, col4 = st.columns(4)
col1.metric("Registros", fmt(len(df), 0), help="Cada registro es un país en un año.")
col2.metric("Países", fmt(df["Country"].nunique(), 0))
col3.metric(
    f"Promedio: {variable_nombre}", fmt(serie.mean(), 1),
    help="Suma de los valores dividida entre la cantidad de datos.",
)
col4.metric(
    "Variación (desviación estándar)", fmt(serie.std(), 1),
    help="Indica qué tan separados están los datos del promedio. "
         "Un número alto significa que hay mucha diferencia entre países.",
)
st.caption(f"Promedio y variación calculados con {fmt(len(serie), 0)} datos disponibles de la variable elegida.")

columnas_tabla = {
    "Country": "País", "Year": "Año", "Grupo": "Tipo de país",
    "Life expectancy": "Esperanza de vida (años)", "Schooling": "Años de escuela",
    "Adult Mortality": "Mortalidad adulta (por 1.000)", "GDP": "PIB por habitante (USD)",
}
tabla = df[list(columnas_tabla)].rename(columns=columnas_tabla)
st.dataframe(tabla, hide_index=True)
st.download_button(
    "Descargar datos filtrados (CSV)",
    tabla.to_csv(index=False).encode("utf-8"),
    file_name="datos_filtrados.csv",
    mime="text/csv",
)

# ---------------------------------------------------------------------------
# 4. VISUALIZACIONES (se actualizan con los filtros)
# ---------------------------------------------------------------------------
st.header("2. Visualizaciones")
st.caption("Los gráficos reflejan los filtros del menú lateral.")

fila1_a, fila1_b = st.columns(2)
with fila1_a:
    mostrar(grafico_tendencia(df))
    st.caption("Cada línea es el promedio de los países de ese tipo en cada año.")
with fila1_b:
    mostrar(grafico_dispersion(df))
    datos_r = df.dropna(subset=["Schooling", "Life expectancy"])
    if len(datos_r) >= 3 and datos_r["Schooling"].nunique() > 1:
        r = datos_r["Schooling"].corr(datos_r["Life expectancy"])
        st.caption(
            f"Cada punto es un país en un año. Fuerza de la relación (de -1 a 1): {fmt(r, 2)}. "
            "Que dos cosas vayan juntas no prueba que una cause la otra."
        )

fila2_a, fila2_b = st.columns(2)
with fila2_a:
    mostrar(grafico_caja(df))
    st.caption("La caja contiene al 50 % central de los países; los puntos sueltos son casos extremos.")
with fila2_b:
    mostrar(grafico_violin(df))
    st.caption(
        f"Nivel Bajo: hasta {fmt(Q1, 1)} años de vida; Medio: entre {fmt(Q1, 1)} y {fmt(Q3, 1)}; "
        f"Alto: más de {fmt(Q3, 1)}. Cuanto más ancho el dibujo, más países en ese valor."
    )

# ---------------------------------------------------------------------------
# 5. VALIDACIÓN ESTADÍSTICA
# ---------------------------------------------------------------------------
st.header("3. Validación estadística")
st.markdown(
    "**La pregunta:** ¿la diferencia de años de vida entre países desarrollados y "
    "en desarrollo es real o podría ser casualidad de los datos?"
)

# 5.1 Resultado de la Tarea 3 (todos los datos, sin filtros)
base = comparar_grupos(df_completo)
c1, c2, c3 = st.columns(3)
c1.metric("Vida promedio, países desarrollados", f"{fmt(base['media_desarrollado'], 1)} años")
c2.metric("Vida promedio, países en desarrollo", f"{fmt(base['media_desarrollo'], 1)} años")
c3.metric("Diferencia", f"{fmt(base['diferencia'], 1)} años")

st.success(
    f"**Resultado:** la diferencia es real. La probabilidad de ver una diferencia tan grande "
    f"(unos {fmt(base['diferencia'], 0)} años) solo por casualidad es prácticamente cero "
    "(menor que 1 en mil). Para estar seguros, repetimos la comparación usando un solo "
    "promedio por país, y la conclusión fue la misma."
)
st.caption(
    "Este resultado usa todos los datos (2000-2015) y es el mismo de la Tarea 3. "
    "No depende de los filtros."
)

# 5.2 Comparación con los filtros activos (si hay datos de los dos grupos)
st.subheader("¿Y con los filtros que elegiste?")
actual = comparar_grupos(df)
if actual is None:
    st.info("Para comparar necesito países de los dos tipos. Selecciona «Todos» en «Tipo de país».")
elif actual["p"] < 0.05:
    st.write(
        f"Con los filtros actuales, los países desarrollados viven en promedio "
        f"**{fmt(actual['diferencia'], 1)} años más**, y la diferencia es lo bastante grande "
        "como para no atribuirla al azar."
    )
else:
    st.write(
        f"Con los filtros actuales la diferencia es de {fmt(actual['diferencia'], 1)} años, "
        "pero no es suficiente para descartar que se deba al azar."
    )

# 5.3 Detalle técnico, opcional, para quien quiera verlo
por_pais = df_completo.groupby(["Country", "Grupo"], as_index=False)["Life expectancy"].mean()
prueba_pais = stats.ttest_ind(
    por_pais.loc[por_pais["Grupo"] == "En desarrollo", "Life expectancy"].dropna(),
    por_pais.loc[por_pais["Grupo"] == "Desarrollado", "Life expectancy"].dropna(),
    equal_var=False,
)
with st.expander("Detalle técnico (opcional)"):
    st.markdown(
        f"- Prueba t de Welch con todos los registros: t = {fmt(base['t'], 2)}, valor p < 0,001 "
        f"(n = {fmt(base['n_desarrollo'], 0)} en desarrollo y {fmt(base['n_desarrollado'], 0)} desarrollados).\n"
        f"- Repetida con un promedio por país: t = {fmt(prueba_pais.statistic, 2)}, "
        f"valor p < 0,001 (se usa porque los registros de un mismo país no son independientes).\n"
        "- Hipótesis nula: ambos grupos tienen la misma esperanza de vida media. Nivel de significancia: 0,05."
    )

# ---------------------------------------------------------------------------
# 6. HALLAZGOS: NARRATIVA PARA AUDIENCIA NO TÉCNICA
# ---------------------------------------------------------------------------
st.header("4. Hallazgos")

st.subheader("¿Qué analicé?")
st.markdown(
    "Revisé datos de **193 países entre 2000 y 2015**, publicados por la Organización Mundial "
    "de la Salud y el Banco Mundial. Para cada país y año tengo cuántos años se espera que viva "
    "su gente, cuántos años de escuela tiene en promedio, cuántos adultos mueren y si el país "
    "se considera «desarrollado» o «en desarrollo»."
)

st.subheader("¿Qué encontré?")
st.markdown(
    "- En los países desarrollados la gente vive en promedio unos **79 años**; en los países "
    "en desarrollo, unos **67**. Son cerca de **12 años de diferencia**, y no es casualidad.\n"
    "- Entre 2000 y 2015 **todos mejoraron**, y los países en desarrollo ganaron más años "
    "(cerca de 5, frente a cerca de 4). Aun así, la distancia entre ambos grupos solo bajó de "
    "12,2 a 11 años.\n"
    "- Los países donde la gente estudia más años **también tienden a vivir más**.\n"
    "- Entre 2000 y 2008 murieron muchos más adultos de lo normal en algunos países del sur de África."
)
g1, g2 = st.columns(2)
with g1:
    mostrar(grafico_tendencia(df_completo))
with g2:
    mostrar(grafico_dispersion(df_completo))

st.subheader("¿Qué significa?")
st.markdown(
    "La brecha entre países ricos y pobres en años de vida es real, pero se cierra despacio. "
    "Que estudiar más y vivir más vayan de la mano **no demuestra** que la escuela alargue la "
    "vida: lo más probable es que ambas cosas reflejen que un país tiene más recursos, mejores "
    "servicios de salud y más oportunidades. Además, estos datos describen **promedios de "
    "países**, no de personas, y algunos valores faltan o parecen errores de registro; por eso "
    "los resultados indican tendencias, no causas."
)

st.subheader("¿Qué se recomendaría?")
st.markdown(
    "1. **Dar prioridad a los países con más muertes de adultos**, que fueron los más golpeados "
    "entre 2000 y 2008, y hacerles seguimiento.\n"
    "2. **Mirar la educación como una señal de alerta, no como la única solución:** acompañarla "
    "de ingresos, salud y servicios básicos.\n"
    "3. **Antes de invertir, completar la información:** conseguir las causas de las muertes y "
    "revisar los datos que parecen incorrectos (por ejemplo, países con 0 años de escuela)."
)

# ---------------------------------------------------------------------------
# ACERCA DEL ANÁLISIS
# ---------------------------------------------------------------------------
with st.expander("Acerca del análisis"):
    st.markdown(
        "- **Fuente:** *Life Expectancy (WHO)*, Kaggle (datos de la OMS y del Banco Mundial).\n"
        "- **Limitaciones:** hay datos faltantes (por ejemplo, población y PIB) y algunos valores "
        "sospechosos; los resultados describen asociaciones, no causas.\n"
        "- **Autor:** Daniel Esteven Cano Melo. Curso Programación para el análisis de datos, "
        "Universidad Nacional Abierta y a Distancia (UNAD), Tarea 4, Grupo 47."
    )
