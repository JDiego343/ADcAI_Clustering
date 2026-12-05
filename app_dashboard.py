import streamlit as st
import pandas as pd
import plotly.express as px
from utils import (analyze_customers, build_cluster_scatter_plot,
                   get_cluster_mapping, CLUSTER_INFO, SEGMENTS)

st.set_page_config(page_title="Andes Retail - Dashboard", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv('segmented_customers.csv')


try:
    df = load_data()
    mapping = get_cluster_mapping(df)
except Exception as e:
    st.error(f"Error loading dashboard resources: {e}")
    st.stop()

st.title("Andes Retail 📊 Customer Segment Dashboard")

# ------------------ SIDEBAR FILTERS ------------------
st.sidebar.header("⚙️ Dashboard Filters")

unique_countries = sorted(df['Pais'].unique().tolist())
unique_categories = sorted(df['Categoria_Favorita'].unique().tolist())
unique_channels = sorted(df['Canal_Principal'].dropna().unique().tolist())

selected_clusters = st.sidebar.multiselect("Select Segments / Clusters:", SEGMENTS, default=SEGMENTS)
selected_countries = st.sidebar.multiselect("Select Countries:", unique_countries, default=unique_countries)
selected_categories = st.sidebar.multiselect("Select Favorite Categories:", unique_categories, default=unique_categories)
selected_channels = st.sidebar.multiselect("Select Main Channels:", unique_channels, default=unique_channels)

min_spend, max_spend = float(df['Gasto_Total_USD'].min()), float(df['Gasto_Total_USD'].max())
min_recency, max_recency = int(df['Recencia_Dias'].min()), int(df['Recencia_Dias'].max())

selected_spend_range = st.sidebar.slider("Total Spend Range (USD):", min_spend, max_spend, (min_spend, max_spend))
selected_recency_range = st.sidebar.slider("Recency Range (Days):", min_recency, max_recency, (min_recency, max_recency))

kpis, df_filtered = analyze_customers(
    df,
    cluster_labels=selected_clusters,
    countries=selected_countries,
    categories=selected_categories,
    channels=selected_channels,
    spend_range=selected_spend_range,
    recency_range=selected_recency_range,
    mapping=mapping,
)

st.sidebar.markdown("---")
st.sidebar.subheader("📥 Export Filtered Data")
st.sidebar.download_button(
    label="Download CSV File",
    data=df_filtered.to_csv(index=False).encode('utf-8'),
    file_name='filtered_customer_segments.csv',
    mime='text/csv'
)

if df_filtered.empty:
    st.warning("No customers match the selected filters.")
    st.stop()

# ------------------ TABS ------------------
tab1, tab2 = st.tabs(["🎯 Executive Summary & KPIs", "📈 Interactive Dimensional Scatter"])

with tab1:
    st.subheader("Key Performance Indicators (Filtered Base)")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Selected Customers", f"{kpis['client_count']:,} users")
    col2.metric("Avg Spend (USD)", f"${kpis['mean_gasto_total_usd']:,.2f}")
    col3.metric("Avg Recency", f"{kpis['mean_recency_days']:.1f} days")
    col4.metric("Avg Satisfaction", f"{kpis['mean_satisfaction']:.2f} / 5.0" if kpis['mean_satisfaction'] is not None else "N/A")

    st.markdown("---")
    st.subheader("Cluster Comparison & Commercial Strategies")

    cluster_grouped = df_filtered.groupby('Cluster').agg(
        count=('Gasto_Total_USD', 'count'),
        avg_spend=('Gasto_Total_USD', 'mean'),
        avg_recency=('Recencia_Dias', 'mean'),
        avg_satisfaction=('Puntaje_Satisfaccion', 'mean')
    ).reset_index()

    cluster_grouped['Segment'] = cluster_grouped['Cluster'].map(mapping)
    cluster_grouped['Description'] = cluster_grouped['Segment'].map(lambda x: CLUSTER_INFO[x]['desc'])
    cluster_grouped['Commercial Offer'] = cluster_grouped['Segment'].map(lambda x: CLUSTER_INFO[x]['offer'])
    cluster_grouped['order'] = cluster_grouped['Segment'].map(SEGMENTS.index)
    cluster_grouped = cluster_grouped.sort_values('order')

    cluster_grouped = cluster_grouped[['Segment', 'count', 'avg_spend', 'avg_recency', 'avg_satisfaction', 'Description', 'Commercial Offer']]
    cluster_grouped = cluster_grouped.rename(columns={
        'count': 'Customer Count', 'avg_spend': 'Avg Spend (USD)',
        'avg_recency': 'Avg Recency (Days)', 'avg_satisfaction': 'Avg Satisfaction'
    })
    st.dataframe(cluster_grouped.style.format({
        'Avg Spend (USD)': '${:,.2f}',
        'Avg Recency (Days)': '{:.1f}',
        'Avg Satisfaction': '{:.2f}'
    }), use_container_width=True)

    st.markdown("---")
    st.subheader("Customer Composition Charts")
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("**Segment Distribution by Country**")
        country_segment = df_filtered.groupby(['Pais', 'Cluster']).size().reset_index(name='Count')
        country_segment['Segment'] = country_segment['Cluster'].map(mapping)
        st.plotly_chart(px.bar(country_segment, x='Pais', y='Count', color='Segment', barmode='group',
                               category_orders={'Segment': SEGMENTS},
                               color_discrete_sequence=px.colors.qualitative.Safe), use_container_width=True)

    with col_right:
        st.markdown("**Segment Distribution by Favorite Category**")
        cat_segment = df_filtered.groupby(['Categoria_Favorita', 'Cluster']).size().reset_index(name='Count')
        cat_segment['Segment'] = cat_segment['Cluster'].map(mapping)
        st.plotly_chart(px.bar(cat_segment, x='Categoria_Favorita', y='Count', color='Segment', barmode='stack',
                               category_orders={'Segment': SEGMENTS},
                               color_discrete_sequence=px.colors.qualitative.Safe), use_container_width=True)

with tab2:
    st.subheader("2D & 3D Interactive Spatial Visualization")
    st.markdown("Select axes to visualize segment separation; hover over points for customer details.")

    sc_col1, sc_col2, sc_col3, sc_col4 = st.columns(4)
    plot_dim = sc_col1.radio("Dimension Viewport:", options=['2D', '3D'], horizontal=True)

    numeric_axis_options = ['Gasto_Total_USD', 'Recencia_Dias', 'Frecuencia_Compras',
                            'Antiguedad_Meses', 'Articulos_Por_Orden', 'Puntaje_Satisfaccion']

    x_axis = sc_col2.selectbox("X Axis Component:", numeric_axis_options, index=0)
    y_axis = sc_col3.selectbox("Y Axis Component:", numeric_axis_options, index=1)
    z_axis = sc_col4.selectbox("Z Axis Component:", numeric_axis_options, index=2) if plot_dim == '3D' else None

    scatter_fig = build_cluster_scatter_plot(df_filtered, mapping, plot_type=plot_dim,
                                             x_col=x_axis, y_col=y_axis, z_col=z_axis)
    st.plotly_chart(scatter_fig, use_container_width=True)
