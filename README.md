# 🌍 Esperanza de vida en el mundo (2000-2015): dashboard interactivo

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://TU-APP.streamlit.app)

## Descripción del proyecto

Este proyecto convierte el análisis exploratorio de datos (EDA) de la Tarea 3 del curso *Programación para el análisis de datos* en un **dashboard interactivo** pensado para personas que no son expertas en estadística, como directivos o tomadores de decisiones. No es un análisis nuevo: son los mismos datos y las mismas conclusiones, presentados de forma accesible y que se actualizan con filtros.

El conjunto de datos es **Life Expectancy (WHO)**, publicado en Kaggle, con datos de la Organización Mundial de la Salud y del Banco Mundial: 2.938 registros de 193 países entre 2000 y 2015, con variables de salud, economía y educación, y la clasificación de cada país como desarrollado o en desarrollo. Se eligió porque mezcla salud pública y economía, tiene dimensión temporal y presenta los problemas típicos de un EDA real (valores faltantes, valores atípicos y variables muy asimétricas).

El dashboard incluye filtros en el menú lateral (tipo de país, rango de años y años de escuela), métricas y tabla de datos filtrables, cuatro gráficos que se actualizan con los filtros, la validación estadística (prueba t) explicada en lenguaje cotidiano y una narrativa de hallazgos y recomendaciones.

## Dashboard publicado

👉 **https://dashboard-esperanza-vida-hzvcbe7ktroehdzyuswtko.streamlit.app/**

![Dashboard: inicio](docs/dashboard_inicio.png)

![Dashboard: visión completa](docs/dashboard_completo.png)

## Hallazgos principales del EDA

1. **Brecha de unos 12 años:** la esperanza de vida promedio es de 79,2 años en países desarrollados y de 67,1 en países en desarrollo. La prueba t de Welch confirma que no es casualidad (t = −47,87; con un promedio por país, t = −13,36; p < 0,001).
2. **Mejora con convergencia lenta:** entre 2000 y 2015 los países en desarrollo ganaron 5,07 años y los desarrollados 3,91; la brecha bajó de 12,18 a 11,02 años.
3. **Escolaridad y longevidad van juntas (r = 0,752), pero no hay prueba de causa:** dentro de cada grupo la relación baja (0,395 en desarrollados y 0,688 en desarrollo), lo que sugiere un factor común como el nivel de desarrollo.
4. **Mortalidad adulta atípica:** hay 82 registros extremos, todos de países en desarrollo, y 69 de ellos entre 2000 y 2008, concentrados en el sur de África.
5. **Calidad de los datos:** 14 de las 22 columnas tienen valores faltantes y el PIB por habitante es muy asimétrico (asimetría = 3,21).

## Instalación y ejecución local

Requisitos: Python 3.10 o superior.

1. Clonar el repositorio y entrar a la carpeta:
   ```bash
   git clone https://github.com/danielmc-ing/dashboard-esperanza-vida.git
   cd dashboard-esperanza-vida
   ```
2. (Opcional, recomendado) crear y activar un entorno virtual:
   ```bash
   python -m venv venv
   source venv/bin/activate        # En Windows: venv\Scripts\activate
   ```
3. Instalar las dependencias:
   ```bash
   pip install -r requirements.txt
   ```
4. Ejecutar la aplicación:
   ```bash
   streamlit run app.py
   ```
5. Abrir en el navegador: <http://localhost:8501>

## Estructura del repositorio

| Archivo | Contenido |
|---|---|
| `app.py` | Código del dashboard (comentado) |
| `Life_Expectancy_Data.csv` | Dataset utilizado |
| `requirements.txt` | Librerías necesarias |
| `docs/` | Capturas de pantalla del dashboard |

## Autor

**Daniel Esteven Cano Melo** · Curso Programación para el análisis de datos (203008069) · Universidad Nacional Abierta y a Distancia (UNAD) · Grupo 47 · Tarea 4 · diciembre de 2026
