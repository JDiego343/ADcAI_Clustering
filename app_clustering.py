import streamlit as st
import pandas as pd
import joblib
from utils import predict_customer_segment, get_cluster_mapping  # imported first so joblib can resolve utils.FeatureWeighter

st.set_page_config(page_title="Andes Retail - Segment Prediction", layout="wide")


@st.cache_resource
def load_pipeline():
    return joblib.load('kmeans_pipeline.joblib')


@st.cache_data
def load_data():
    return pd.read_csv('segmented_customers.csv')


try:
    pipeline = load_pipeline()
    df = load_data()
    mapping = get_cluster_mapping(df)
except Exception as e:
    st.error(f"Error loading prediction resources: {e}")
    st.stop()

unique_countries = sorted(df['Pais'].unique().tolist())
unique_categories = sorted(df['Categoria_Favorita'].unique().tolist())
unique_channels = sorted(df['Canal_Principal'].dropna().unique().tolist())

st.title("Andes Retail 🔮 New Customer Segment Prediction")
st.write("Enter the attributes of a prospective customer to classify them with the trained clustering pipeline.")

with st.form("new_customer"):
    c1, c2, c3 = st.columns(3)
    pais = c1.selectbox("Country (Pais):", options=unique_countries)
    cat_favorita = c2.selectbox("Favorite Category (Categoria Favorita):", options=unique_categories)
    canal_principal = c3.selectbox("Main Channel (Canal Principal):", options=unique_channels)

    c4, c5, c6 = st.columns(3)
    antiguedad_meses = c4.number_input("Tenure Months (Antiguedad Meses):", min_value=0, max_value=240, value=12)
    recencia_dias = c5.number_input("Recency Days (Recencia Dias):", min_value=0, max_value=365, value=30)
    frecuencia_compras = c6.number_input("Purchase Frequency (Frecuencia Compras):", min_value=1, max_value=100, value=5)

    c7, c8, c9 = st.columns(3)
    gasto_total_usd = c7.number_input("Total Spend USD (Gasto Total USD):", min_value=0.0, max_value=100000.0, value=250.0)
    articulos_por_orden = c8.number_input("Average Items Per Order:", min_value=1.0, max_value=100.0, value=2.5)
    descuento_promedio = c9.slider("Average Discount % (Descuento Promedio Pct):", min_value=0.0, max_value=100.0, value=10.0)

    puntaje_satisfaccion = st.slider("Satisfaction Score (Puntaje Satisfaccion):", min_value=1.0, max_value=5.0, value=4.0, step=0.1)

    submit_button = st.form_submit_button("Predict Segment")

if submit_button:
    input_payload = {
        'Pais': pais,
        'Categoria_Favorita': cat_favorita,
        'Canal_Principal': canal_principal,
        'Antiguedad_Meses': int(antiguedad_meses),
        'Recencia_Dias': int(recencia_dias),
        'Frecuencia_Compras': int(frecuencia_compras),
        'Gasto_Total_USD': float(gasto_total_usd),
        'Articulos_Por_Orden': float(articulos_por_orden),
        'Descuento_Promedio_Pct': float(descuento_promedio),
        'Puntaje_Satisfaccion': float(puntaje_satisfaccion)
    }

    result = predict_customer_segment(pipeline, input_payload, mapping)

    if result['status'] == 'success':
        seg_name = result['segment_name']
        st.success(f"🎯 Predicted Customer Segment: **{seg_name}** (Cluster ID: {result['cluster_id']})")

        p1, p2 = st.columns(2)
        p1.markdown(f"**Profile Description:**\n\n{result['description']}")
        p2.info(f"**Recommended Commercial Activation Campaign:**\n\n{result['offer']}")

        st.markdown("#### Customer Profile Comparison vs Cluster Average")
        seg_mean = df[df['Cluster'] == result['cluster_id']][
            ['Gasto_Total_USD', 'Recencia_Dias', 'Frecuencia_Compras', 'Puntaje_Satisfaccion']
        ].mean()

        comparison_df = pd.DataFrame({
            'Metric': ['Total Spend (USD)', 'Recency (Days)', 'Purchase Frequency', 'Satisfaction Score'],
            'New Customer': [gasto_total_usd, recencia_dias, frecuencia_compras, puntaje_satisfaccion],
            f'Segment {seg_name} Mean': [
                seg_mean['Gasto_Total_USD'], seg_mean['Recencia_Dias'],
                seg_mean['Frecuencia_Compras'], seg_mean['Puntaje_Satisfaccion']
            ]
        })
        st.dataframe(comparison_df.style.format({
            'New Customer': '{:.2f}',
            f'Segment {seg_name} Mean': '{:.2f}'
        }), use_container_width=True)
    else:
        st.error(f"Pipeline execution error: {result.get('message', 'Unknown Error')}")
