import pandas as pd
import plotly.express as px

CLUSTER_ID_TO_NAME = {0: "VIP", 1: "Gold", 2: "Potential", 3: "Low Relevance"}
NAME_TO_CLUSTER_ID = {v: k for k, v in CLUSTER_ID_TO_NAME.items()}

CLUSTER_INFO = {
    "VIP": {
        "desc": "Highly valuable customers with high frequency, maximum spending, and top satisfaction scores.",
        "offer": "Exclusive loyalty tier, personal account manager, first access to new releases."
    },
    "Gold": {
        "desc": "Loyal and consistent customers with strong spending patterns and solid satisfaction.",
        "offer": "Free express shipping and 15% discount vouchers on monthly milestones."
    },
    "Potential": {
        "desc": "Inconsistent or slightly inactive shoppers but with high historical average order values.",
        "offer": "Targeted re-engagement campaigns and limited-time category flash discounts."
    },
    "Low Relevance": {
        "desc": "Dormant or high-recency occasional shoppers with lower spending and low satisfaction.",
        "offer": "Aggressive markdown clearance promotions and reactivation email sequences."
    },
}


def predict_customer_segment(pipeline, payload):
    """pipeline: loaded sklearn Pipeline (or a path to its .joblib). payload: dict of features."""
    try:
        if isinstance(pipeline, str):
            import joblib
            pipeline = joblib.load(pipeline)
        row = pd.DataFrame([payload])
        cluster_id = int(pipeline.predict(row)[0])
        name = CLUSTER_ID_TO_NAME[cluster_id]
        return {
            "status": "success",
            "cluster_id": cluster_id,
            "segment_name": name,
            "description": CLUSTER_INFO[name]["desc"],
            "offer": CLUSTER_INFO[name]["offer"],
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


def analyze_customers(df, cluster_labels, countries, categories, channels, spend_range, recency_range):
    """Filters the base and returns (kpis dict, filtered df)."""
    ids = [NAME_TO_CLUSTER_ID[c] for c in cluster_labels]
    mask = (
        df["Cluster"].isin(ids)
        & df["Pais"].isin(countries)
        & df["Categoria_Favorita"].isin(categories)
        & df["Canal_Principal"].isin(channels)
        & df["Gasto_Total_USD"].between(*spend_range)
        & df["Recencia_Dias"].between(*recency_range)
    )
    out = df[mask].copy()
    kpis = {
        "client_count": len(out),
        "mean_gasto_total_usd": out["Gasto_Total_USD"].mean() if len(out) else 0.0,
        "mean_recency_days": out["Recencia_Dias"].mean() if len(out) else 0.0,
        "mean_satisfaction": out["Puntaje_Satisfaccion"].mean() if len(out) else None,
    }
    return kpis, out


def build_cluster_scatter_plot(df, plot_type="2D", x_col=None, y_col=None, z_col=None):
    """2D/3D Plotly scatter colored by segment name."""
    data = df.copy()
    data["Segment"] = data["Cluster"].map(CLUSTER_ID_TO_NAME)
    hover = ["Pais", "Categoria_Favorita", "Canal_Principal",
             "Gasto_Total_USD", "Recencia_Dias", "Puntaje_Satisfaccion"]
    common = dict(color="Segment", hover_data=hover,
                  category_orders={"Segment": list(CLUSTER_ID_TO_NAME.values())},
                  color_discrete_sequence=px.colors.qualitative.Safe)
    if plot_type == "3D" and z_col:
        return px.scatter_3d(data, x=x_col, y=y_col, z=z_col, **common)
    return px.scatter(data, x=x_col, y=y_col, opacity=0.7, **common)
