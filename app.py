import streamlit as st
import pandas as pd
import numpy as np

# Configuración inicial
st.set_page_config(page_title="Sistema de Inteligencia Gremial (SIG)", layout="wide")
st.title("Sistema de Inteligencia Gremial (SIG)")
st.markdown("Plataforma de análisis de datos para la toma de decisiones estratégicas - Modelo de Madurez de Socios.")

# --- CAPA 1: Ingesta y Calidad de Datos (Data Governance) ---
st.header("1. Capa de Ingesta y Calidad de Datos")

@st.cache_data
def load_data(uploaded_file):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        try:
            df = pd.read_csv("datos_socios.csv")
        except FileNotFoundError:
            st.error("No se encontró 'datos_socios.csv'. Por favor, genera los datos de prueba o sube un archivo.")
            return None
    return df

uploaded_file = st.file_uploader("Sube el archivo de socios (CSV)", type="csv")
df = load_data(uploaded_file)

if df is not None:
    st.subheader("Análisis Exploratorio Automático (EDA)")

    col1, col2 = st.columns(2)
    with col1:
        st.write("Vista previa de los datos:")
        st.dataframe(df.head())
    with col2:
        st.write("Estadísticas descriptivas:")
        st.dataframe(df.describe())

    # Detección de Outliers (Rango Intercuartílico - IQR)
    st.subheader("Detección de Valores Atípicos (Outliers)")

    def detect_outliers_iqr(data, column):
        Q1 = data[column].quantile(0.25)
        Q3 = data[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        # Marcar outliers
        data[f'Outlier_{column}'] = ((data[column] < lower_bound) | (data[column] > upper_bound))
        return data, lower_bound, upper_bound

    df, lb_fact, ub_fact = detect_outliers_iqr(df, 'Facturacion_Anual_M')
    outliers_fact = df[df['Outlier_Facturacion_Anual_M']]

    st.write(f"Se detectaron **{len(outliers_fact)}** outliers en 'Facturacion_Anual_M' (fuera del rango [{lb_fact:.2f}, {ub_fact:.2f}]).")
    if not outliers_fact.empty:
        with st.expander("Ver outliers detectados"):
            st.dataframe(outliers_fact)

    # Normalización Min-Max
    st.subheader("Normalización Min-Max")
    st.write("Escalando variables clave a un rango [0, 1] para hacerlas comparables.")

    def min_max_scaling(series):
        return (series - series.min()) / (series.max() - series.min())

    cols_to_normalize = ['Facturacion_Anual_M', 'Asistencias_Eventos', 'Participacion_Comites']

    for col in cols_to_normalize:
        df[f'{col}_Norm'] = min_max_scaling(df[col])

    st.dataframe(df[[col for col in cols_to_normalize] + [f'{col}_Norm' for col in cols_to_normalize]].head())


# --- CAPA 2: Lógica de Negocio (Métrica de Pertinencia MBA) ---
if df is not None:
    st.header("2. Capa de Lógica de Negocio (Métrica de Pertinencia)")
    st.markdown("Algoritmo de Scoring Ponderado y Cálculo de Desviación respecto al 'Socio Ideal'.")

    st.sidebar.header("Ponderaciones Estratégicas")
    peso_influencia = st.sidebar.slider("Peso: Influencia Sectorial (Facturación)", 0.0, 1.0, 0.4)
    peso_participacion = st.sidebar.slider("Peso: Participación Técnica (Asistencias)", 0.0, 1.0, 0.4)
    peso_compromiso = st.sidebar.slider("Peso: Compromiso Institucional (Comités)", 0.0, 1.0, 0.2)

    # Validar que los pesos sumen 1 (aproximadamente)
    total_peso = peso_influencia + peso_participacion + peso_compromiso
    if not np.isclose(total_peso, 1.0):
        st.sidebar.warning(f"La suma de los pesos es {total_peso:.2f}. Se recomienda que sumen 1.0.")

    # Cálculo del Índice de Pertinencia
    df['Indice_Pertinencia'] = (
        (df['Facturacion_Anual_M_Norm'] * peso_influencia) +
        (df['Asistencias_Eventos_Norm'] * peso_participacion) +
        (df['Participacion_Comites_Norm'] * peso_compromiso)
    )

    # Definición del 'Socio Ideal' (Maximos valores en el índice = 1.0 con los pesos dados)
    # Como ya están normalizados a 1, el ideal sería simplemente el peso máximo posible
    valor_socio_ideal = total_peso

    # Socio promedio
    socio_promedio = df['Indice_Pertinencia'].mean()
    desviacion_ideal = valor_socio_ideal - socio_promedio

    col1, col2, col3 = st.columns(3)
    col1.metric("Socio Ideal (Puntaje Máx)", f"{valor_socio_ideal:.2f}")
    col2.metric("Socio Promedio (Pertinencia)", f"{socio_promedio:.2f}")
    col3.metric("Brecha (Desviación del Ideal)", f"{desviacion_ideal:.2f}")

    st.write("Top 5 Socios con mayor Índice de Pertinencia:")
    st.dataframe(df[['ID_Socio', 'Industria', 'Indice_Pertinencia']].sort_values(by='Indice_Pertinencia', ascending=False).head())

# --- CAPA 3: Analítica Avanzada ---
if df is not None:
    from sklearn.cluster import KMeans
    st.header("3. Capa de Analítica Avanzada")

    st.subheader("Clustering (K-Means)")
    st.write("Agrupación de socios basada en su comportamiento (variables normalizadas).")

    # K-Means clustering
    n_clusters = st.slider("Número de Segmentos (Clusters)", 2, 6, 3)
    features_clustering = ['Facturacion_Anual_M_Norm', 'Asistencias_Eventos_Norm', 'Participacion_Comites_Norm']

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df['Cluster'] = kmeans.fit_predict(df[features_clustering])

    st.write(f"Se generaron {n_clusters} segmentos. Vista de los promedios por cluster:")
    cluster_means = df.groupby('Cluster')[['Facturacion_Anual_M', 'Asistencias_Eventos', 'Participacion_Comites', 'Indice_Pertinencia']].mean()
    st.dataframe(cluster_means)

    # Índice de Churn Probable
    st.subheader("Índice de Churn Probable (Alerta Temprana)")
    umbral_churn = st.slider("Umbral Crítico de Pertinencia (bajo este valor = Riesgo de Deserción)", 0.0, float(valor_socio_ideal), 0.2)

    df['Riesgo_Desercion'] = df['Indice_Pertinencia'] < umbral_churn
    socios_en_riesgo = df[df['Riesgo_Desercion']]

    st.metric("Socios en Riesgo de Deserción", f"{len(socios_en_riesgo)} ({len(socios_en_riesgo)/len(df)*100:.1f}%)")

    if not socios_en_riesgo.empty:
        with st.expander("Ver Socios en Riesgo (Marcados en Rojo)"):
            st.dataframe(socios_en_riesgo[['ID_Socio', 'Industria', 'Indice_Pertinencia']].style.map(lambda x: 'background-color: #ffcccc', subset=['Indice_Pertinencia']))

# --- CAPA 4: Visualización Científica (Streamlit Dashboard) ---
if df is not None:
    import plotly.express as px
    import plotly.graph_objects as go

    st.header("4. Capa de Visualización Científica")

    # Filtros Dinámicos
    st.subheader("Filtros Dinámicos")
    col_f1, col_f2 = st.columns(2)

    industrias_disponibles = df['Industria'].unique().tolist()
    industria_seleccionada = col_f1.multiselect("Filtrar por Industria", industrias_disponibles, default=industrias_disponibles)

    rango_antiguedad = col_f2.slider("Filtrar por Antigüedad (Años)", int(df['Antiguedad_Anios'].min()), int(df['Antiguedad_Anios'].max()), (int(df['Antiguedad_Anios'].min()), int(df['Antiguedad_Anios'].max())))

    df_filtrado = df[
        (df['Industria'].isin(industria_seleccionada)) &
        (df['Antiguedad_Anios'] >= rango_antiguedad[0]) &
        (df['Antiguedad_Anios'] <= rango_antiguedad[1])
    ]

    st.write(f"Mostrando datos para **{len(df_filtrado)}** socios filtrados.")

    # Frontera de Eficiencia
    st.subheader("Frontera de Eficiencia: Costo vs. Pertinencia")

    fig_frontera = px.scatter(
        df_filtrado,
        x='Costo_Servicio',
        y='Indice_Pertinencia',
        color='Cluster',
        hover_data=['ID_Socio', 'Industria', 'Facturacion_Anual_M'],
        title="Costo de Servir al Socio vs. Valor de Pertinencia",
        labels={'Costo_Servicio': 'Costo de Servicio ($)', 'Indice_Pertinencia': 'Índice de Pertinencia'}
    )
    # Línea base de pertinencia promedio
    fig_frontera.add_hline(y=socio_promedio, line_dash="dash", line_color="green", annotation_text="Pertinencia Promedio")
    # Línea de Costo promedio
    fig_frontera.add_vline(x=df_filtrado['Costo_Servicio'].mean(), line_dash="dash", line_color="red", annotation_text="Costo Promedio")

    st.plotly_chart(fig_frontera, use_container_width=True)

    # Simulador de Impacto (Monte Carlo Simplificado)
    st.subheader("Simulador de Impacto Estratégico (Monte Carlo Simplificado)")
    st.write("Simulación de variaciones aleatorias (±10%) en las ponderaciones actuales para observar la estabilidad de la salud general del gremio (Pertinencia Promedio).")

    if st.button("Ejecutar Simulación (1000 iteraciones)"):
        n_iters = 1000
        resultados_sim = []

        for _ in range(n_iters):
            # Variar pesos +/- 10%
            var_inf = peso_influencia * np.random.uniform(0.9, 1.1)
            var_part = peso_participacion * np.random.uniform(0.9, 1.1)
            var_comp = peso_compromiso * np.random.uniform(0.9, 1.1)

            # Normalizar para que sumen 1 (opcional, pero mantiene consistencia)
            suma_var = var_inf + var_part + var_comp
            var_inf /= suma_var
            var_part /= suma_var
            var_comp /= suma_var

            # Calcular pertinencia promedio simulada
            pert_simulada = (
                (df_filtrado['Facturacion_Anual_M_Norm'] * var_inf) +
                (df_filtrado['Asistencias_Eventos_Norm'] * var_part) +
                (df_filtrado['Participacion_Comites_Norm'] * var_comp)
            ).mean()

            resultados_sim.append(pert_simulada)

        fig_sim = px.histogram(
            resultados_sim,
            nbins=50,
            title="Distribución de la Pertinencia Promedio bajo Diferentes Escenarios Estratégicos",
            labels={'value': 'Pertinencia Promedio Simulada', 'count': 'Frecuencia'}
        )
        st.plotly_chart(fig_sim, use_container_width=True)
        st.info(f"Pertinencia Promedio Actual (Filtros Aplicados): {df_filtrado['Indice_Pertinencia'].mean():.4f}. Media Simulada: {np.mean(resultados_sim):.4f}")

# --- CAPA 5: Salida de Datos (Reporting y Data Storytelling) ---
if df is not None:
    st.header("5. Salida de Datos y Reporting (Data Storytelling)")

    # Calcular Pareto (el 20% de los socios genera qué % de la pertinencia total)
    df_sorted = df_filtrado.sort_values(by='Indice_Pertinencia', ascending=False)
    top_20_percent = int(len(df_sorted) * 0.2)

    if top_20_percent > 0:
        pertinencia_total = df_sorted['Indice_Pertinencia'].sum()
        pertinencia_top_20 = df_sorted.head(top_20_percent)['Indice_Pertinencia'].sum()

        porcentaje_generado = (pertinencia_top_20 / pertinencia_total) * 100

        st.subheader("Análisis de Pareto (Regla 80/20)")
        st.write(f"El **20%** de sus socios ({top_20_percent} miembros) genera el **{porcentaje_generado:.1f}%** de la pertinencia gremial total.")

        st.subheader("Conclusión y Recomendaciones Automáticas")

        # Generar recomendaciones basadas en los datos
        recomendaciones = []
        if porcentaje_generado > 50: # Concentración alta
             recomendaciones.append("Existe una alta concentración de valor en un grupo reducido de socios. **Recomendación:** Iniciar un programa de fidelización exclusivo para este segmento VIP ('Key Account Management') para asegurar su permanencia.")
        else:
             recomendaciones.append("El valor de pertinencia está distribuido uniformemente. **Recomendación:** Implementar estrategias masivas de 'engagement' para elevar el promedio general.")

        if len(socios_en_riesgo) / len(df) > 0.15: # Más del 15% en riesgo
            recomendaciones.append(f"Atención: El **{(len(socios_en_riesgo)/len(df))*100:.1f}%** de los socios está en riesgo de deserción (alto). **Recomendación:** Activar campañas de retención inmediatas y reevaluar los beneficios ofrecidos a los segmentos de menor participación.")

        # Cluster con menor pertinencia
        cluster_peor_desempeno = cluster_means['Indice_Pertinencia'].idxmin()
        recomendaciones.append(f"El segmento **Cluster {cluster_peor_desempeno}** muestra el desempeño más bajo en la métrica de pertinencia. **Recomendación:** Investigar las barreras de participación de este grupo específico mediante encuestas cualitativas.")

        for rec in recomendaciones:
            st.info(rec)
    else:
        st.write("No hay suficientes datos filtrados para realizar el análisis de Pareto.")
