"""
Dashboard interactivo: esperanza de vida en el mundo (2000-2015)
================================================================
Tarea 4 - Programación para el análisis de datos (UNAD, código 203008069)
Estudiante: Daniel Esteven Cano Melo - Grupo 47

Este dashboard NO es un análisis nuevo: es la versión interactiva y para
público no técnico del EDA de la Tarea 3 (dataset "Life Expectancy (WHO)",
Kaggle; datos de la OMS y de las Naciones Unidas).

Estructura de la aplicación
---------------------------
0. Configuración, constantes y carga de datos (con caché y validación del archivo)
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


def comparar_grupos(df, por_pais=True):
    """Prueba t de Welch: esperanza de vida 'En desarrollo' vs 'Desarrollado'.

    Es la misma prueba de la Tarea 3 (Parte 1.5). Con por_pais=True (resultado
    principal) se usa UN promedio por país, porque los 16 registros anuales de
    un mismo país no son independientes entre sí. Con por_pais=False se usan
    todos los registros país-año (análisis complementario).
    Devuelve None si alguno de los dos grupos tiene menos de 2 datos.
    """
    datos = df.dropna(subset=["Life expectancy"])
    if por_pais:
        datos = datos.groupby(["Country", "Grupo"], as_index=False)["Life expectancy"].mean()
    en_desarrollo = datos.loc[datos["Grupo"] == "En desarrollo", "Life expectancy"]
    desarrollado = datos.loc[datos["Grupo"] == "Desarrollado", "Life expectancy"]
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


@st.cache_data
def pruebas_base(df):
    """Calcula una sola vez las pruebas con todos los datos (no dependen de los filtros)."""
    return comparar_grupos(df, por_pais=True), comparar_grupos(df, por_pais=False)


def avisar_pocos_datos(df, minimo=5):
    """Advierte cuando algún tipo de país queda con muy pocos países tras filtrar."""
    paises = df.groupby("Grupo")["Country"].nunique()
    pocos = [g for g, n in paises.items() if n < minimo]
    if pocos:
        st.warning(
            f"Atención: con los filtros actuales hay muy pocos países de tipo "
            f"{' y '.join(pocos)} (menos de {minimo}). Sus promedios no son representativos."
        )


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
if not RUTA_DATOS.exists():
    st.error(
        f"No se encontró el archivo de datos ({RUTA_DATOS.name}). "
        "Verifica que esté en la misma carpeta que app.py."
    )
    st.stop()
df_completo, Q1, Q3 = cargar_datos()
PAISES_BASE, REGISTROS_BASE = pruebas_base(df_completo)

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
    st.caption(
        "Si estrechas este rango, se excluyen los registros sin dato de escolaridad "
        f"({fmt(df_completo['Schooling'].isna().sum(), 0)} en total)."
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
    "de la Salud y datos económicos de las Naciones Unidas."
)

# Si los filtros no dejan ningún dato, se avisa y se detiene la app
if df.empty:
    st.warning("Los filtros actuales no dejan ningún dato. Amplía los rangos del menú lateral.")
    st.stop()

# Contexto de los filtros activos
texto_escolaridad = (
    "sin restricción" if escolaridad_sel == (ESCOLARIDAD_MIN, ESCOLARIDAD_MAX)
    else f"{fmt(escolaridad_sel[0], 1)} a {fmt(escolaridad_sel[1], 1)} años"
)
st.caption(
    f"**Filtros activos** · Tipo de país: {grupo_sel} · Años: {anios_sel[0]}–{anios_sel[1]} "
    f"· Años de escuela: {texto_escolaridad}"
)
avisar_pocos_datos(df)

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
st.dataframe(
    tabla,
    hide_index=True,
    height=400,
    column_config={
        "Año": st.column_config.NumberColumn(format="%d"),
        "Esperanza de vida (años)": st.column_config.NumberColumn(format="%.1f"),
        "Años de escuela": st.column_config.NumberColumn(format="%.1f"),
        "Mortalidad adulta (por 1.000)": st.column_config.NumberColumn(format="%.0f"),
        "PIB por habitante (USD)": st.column_config.NumberColumn(format="%.0f"),
    },
)
# utf-8-sig agrega una marca (BOM) para que Excel muestre bien las tildes
st.download_button(
    "Descargar datos filtrados (CSV)",
    tabla.to_csv(index=False).encode("utf-8-sig"),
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
    if df["Grupo"].nunique() == 1:
        st.caption("Con los filtros actuales solo queda un tipo de país, por eso hay una sola línea.")
with fila1_b:
    mostrar(grafico_dispersion(df))
    datos_r = df.dropna(subset=["Schooling", "Life expectancy"])
    if (
        len(datos_r) >= 3
        and datos_r["Schooling"].nunique() > 1
        and datos_r["Life expectancy"].nunique() > 1
    ):
        r = datos_r["Schooling"].corr(datos_r["Life expectancy"])
        # La fuerza se describe con palabras (sin mostrar el número) para público no técnico
        fuerza = "fuerte" if abs(r) >= 0.7 else "moderada" if abs(r) >= 0.4 else "débil"
        sentido = "más escuela, más años de vida" if r > 0 else "más escuela, menos años de vida"
        st.caption(
            f"Cada punto es un país en un año. Con los filtros actuales la relación es {fuerza} "
            f"({sentido}). Que dos cosas vayan juntas no prueba que una cause la otra."
        )

fila2_a, fila2_b = st.columns(2)
with fila2_a:
    mostrar(grafico_caja(df))
    st.caption(
        "La caja contiene al 50 % central de los registros y la línea dentro de ella marca el valor "
        "del medio (la mediana); los puntos sueltos son casos extremos."
    )
with fila2_b:
    mostrar(grafico_violin(df))
    st.caption(
        f"Nivel Bajo: hasta {fmt(Q1, 1)} años de vida; Medio: entre {fmt(Q1, 1)} y {fmt(Q3, 1)}; "
        f"Alto: más de {fmt(Q3, 1)}. Cuanto más ancho el dibujo, más registros se concentran en ese valor."
    )

# ---------------------------------------------------------------------------
# 5. VALIDACIÓN ESTADÍSTICA
# ---------------------------------------------------------------------------
st.header("3. Validación estadística")
st.markdown(
    "**La pregunta:** ¿la diferencia de años de vida entre países desarrollados y "
    "en desarrollo es real o podría ser casualidad de los datos?"
)

# 5.1 Resultado con todos los datos (Tarea 3), no depende de los filtros
base = PAISES_BASE
c1, c2, c3 = st.columns(3)
c1.metric("Vida promedio, países desarrollados", f"{fmt(base['media_desarrollado'], 1)} años")
c2.metric("Vida promedio, países en desarrollo", f"{fmt(base['media_desarrollo'], 1)} años")
c3.metric("Diferencia", f"{fmt(base['diferencia'], 1)} años")

st.success(
    "**Resultado:** hay evidencia sólida de que la diferencia no se debe a la casualidad. "
    "Si en realidad ambos tipos de país vivieran lo mismo, sería casi imposible (menos de "
    "1 posibilidad en mil) encontrar una diferencia tan grande como la observada. "
    "Este resultado muestra que la brecha existe, pero no explica por qué."
)
st.caption(
    f"Para comparar de forma justa se usó un promedio por país ({fmt(base['n_desarrollado'], 0)} "
    f"países desarrollados y {fmt(base['n_desarrollo'], 0)} en desarrollo), de modo que ningún "
    "país cuente varias veces. Usa todos los años (2000-2015) y no depende de los filtros."
)

# 5.2 Comparación con los filtros activos (si hay datos de los dos grupos)
st.subheader("¿Y con los filtros que elegiste?")
actual = comparar_grupos(df, por_pais=True)
if actual is None:
    st.info("Para comparar necesito países de los dos tipos. Selecciona «Todos» en «Tipo de país».")
elif actual["p"] < 0.05:
    # El signo de la diferencia indica qué grupo vive más con los filtros activos
    if actual["diferencia"] > 0:
        grupo_mayor, dif = "desarrollados", actual["diferencia"]
    else:
        grupo_mayor, dif = "en desarrollo", -actual["diferencia"]
    st.write(
        f"Con los filtros actuales, los países {grupo_mayor} viven en promedio "
        f"**{fmt(dif, 1)} años más**, una diferencia lo bastante grande "
        "como para que sea difícil atribuirla a la casualidad."
    )
else:
    st.write(
        f"Con los filtros actuales la diferencia es de {fmt(actual['diferencia'], 1)} años, "
        "pero no es suficiente para descartar que se deba a la casualidad."
    )

# 5.3 Detalle técnico, opcional (los cálculos ya están en caché)
def texto_p(p):
    return "< 0,001" if p < 0.001 else fmt(p, 3)

with st.expander("Para quien quiera el detalle estadístico (opcional)"):
    st.markdown(
        f"- **Resultado principal, un promedio por país:** prueba t de Welch, t = {fmt(PAISES_BASE['t'], 2)}, "
        f"valor p {texto_p(PAISES_BASE['p'])} (n = {fmt(PAISES_BASE['n_desarrollo'], 0)} en desarrollo y "
        f"{fmt(PAISES_BASE['n_desarrollado'], 0)} desarrollados).\n"
        f"- **Análisis complementario, todos los registros país-año:** t = {fmt(REGISTROS_BASE['t'], 2)}, "
        f"valor p {texto_p(REGISTROS_BASE['p'])}. Este se interpreta con cautela, porque los registros de "
        "un mismo país no son independientes entre sí.\n"
        "- Hipótesis nula: ambos grupos tienen la misma esperanza de vida media. Nivel de significancia: 0,05.\n"
        "- El valor p es la probabilidad de obtener una diferencia tan extrema como la observada, o más, "
        "si la hipótesis nula fuera cierta."
    )

# ---------------------------------------------------------------------------
# 6. HALLAZGOS: NARRATIVA PARA AUDIENCIA NO TÉCNICA
# ---------------------------------------------------------------------------
st.header("4. Hallazgos")

st.subheader("¿Qué analicé?")
st.markdown(
    "Revisé datos de **193 países entre 2000 y 2015**, publicados por la Organización Mundial "
    "de la Salud y las Naciones Unidas. Para cada país y año tengo cuántos años se espera que viva "
    "su gente, cuántos años de escuela tiene en promedio, cuántos adultos mueren y si el país "
    "se considera «desarrollado» o «en desarrollo»."
)

st.subheader("¿Qué encontré?")
st.markdown(
    "- En los países desarrollados la gente vive en promedio unos **79 años**; en los países "
    "en desarrollo, unos **67**. Son cerca de **12 años de diferencia**, y es muy poco probable "
    "que se deba a la casualidad.\n"
    "- Entre 2000 y 2015 la esperanza de vida promedio **subió en ambos grupos**: unos 5 años en "
    "los países en desarrollo y unos 4 en los desarrollados. De 183 países con datos en 2000 y "
    "2015, 172 ganaron años de vida y 11 no. La distancia entre ambos grupos solo bajó de 12,2 a 11 años.\n"
    "- **Los países donde se estudia más también tienden a vivir más:** los que tienen 15 años de "
    "escuela o más viven en promedio unos 79 años, y los que tienen menos de 8, unos 57.\n"
    "- Hubo 82 casos de mortalidad adulta extrema (más de 459 muertes por cada 1.000 adultos, cuando "
    "tres de cada cuatro registros están por debajo de 228). Todos son de países en desarrollo y 69 "
    "ocurrieron entre 2000 y 2008, sobre todo en el sur de África (análisis de la Tarea 3)."
)
st.caption("Estos dos gráficos muestran los datos completos (2000-2015), sin aplicar los filtros del menú lateral.")
g1, g2 = st.columns(2)
with g1:
    mostrar(grafico_tendencia(df_completo))
with g2:
    mostrar(grafico_dispersion(df_completo))

st.subheader("¿Qué significa?")
st.markdown(
    "La diferencia en años de vida entre países desarrollados y en desarrollo existe y es grande, "
    "pero se reduce despacio. Que estudiar más y vivir más vayan juntos **no demuestra** que estudiar "
    "más, por sí solo, alargue la vida: los países con más recursos suelen tener a la vez más escuelas, "
    "mejores hospitales y mejores ingresos, y cuando se comparan solo países del mismo tipo la relación "
    "se debilita. Estos datos muestran asociaciones, no causas. Además, son promedios de países y no "
    "de personas, y algunos datos faltan o parecen errores de registro."
)

st.subheader("¿Qué se recomendaría?")
st.markdown(
    "1. **Dar prioridad al seguimiento de los países con más muertes de adultos**, que fueron los más "
    "golpeados entre 2000 y 2008.\n"
    "2. **Usar los años de escuela como una señal para detectar dónde hay más necesidad**, e invertir en "
    "educación junto con salud e ingresos, no en lugar de ellos.\n"
    "3. **Antes de invertir, completar la información:** conseguir las causas de las muertes y revisar los "
    "datos que parecen incorrectos (por ejemplo, 26 registros con 0 años de escuela)."
)

# ---------------------------------------------------------------------------
# ACERCA DEL ANÁLISIS
# ---------------------------------------------------------------------------
with st.expander("Acerca del análisis"):
    st.markdown(
        "- **Fuente:** *Life Expectancy (WHO)*, Kaggle (datos de la OMS y de las Naciones Unidas).\n"
        "- **Limitaciones:** hay datos faltantes (por ejemplo, población y PIB) y algunos valores "
        "sospechosos; los resultados describen asociaciones, no causas.\n"
        "- **Autor:** Daniel Esteven Cano Melo. Curso Programación para el análisis de datos, "
        "Universidad Nacional Abierta y a Distancia (UNAD), Tarea 4, Grupo 47."
    )
