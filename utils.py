import pandas as pd
import plotly.express as px
from sklearn.base import BaseEstimator, TransformerMixin


# ---------- Custom transformer (must live here so joblib can unpickle it) ----------
class FeatureWeighter(BaseEstimator, TransformerMixin):
    def __init__(self, feature_cols, weight_cols, weight_factor=1.0):
        self.feature_cols = feature_cols
        self.weight_cols = weight_cols
        self.weight_factor = weight_factor

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_copy = X.copy()
        feature_list = list(self.feature_cols)
        for col in self.weight_cols:
            for idx, f_name in enumerate(feature_list):
                if f_name == col or f_name.startswith(f"{col}_"):
                    X_copy[:, idx] *= self.weight_factor
        return X_copy


# ---------- Segment definitions ----------
SEGMENTS = ["VIP", "Gold", "Potential", "Low Relevance"]  # best -> worst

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


def get_cluster_mapping(df):
    """Cluster ID -> segment name, ranked by z(spend) + z(frequency) - z(recency) of cluster means."""
    g = df.groupby("Cluster")[["Gasto_Total_USD", "Frecuencia_Compras", "Recencia_Dias"]].mean()
    z = (g - g.mean()) / g.std(ddof=0)
    score = z["Gasto_Total_USD"] + z["Frecuencia_Compras"] - z["Recencia_Dias"]
    order = score.sort_values(ascending=False).index.tolist()
    return {int(cid): SEGMENTS[i] for i, cid in enumerate(order)}


def predict_customer_segment(pipeline, payload, mapping):
    try:
        row = pd.DataFrame([payload])
        cluster_id = int(pipeline.predict(row)[0])
        name = mapping[cluster_id]
        return {
            "status": "success",
            "cluster_id": cluster_id,
            "segment_name": name,
            "description": CLUSTER_INFO[name]["desc"],
            "offer": CLUSTER_INFO[name]["offer"],
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


def analyze_customers(df, cluster_labels, countries, categories, channels,
                      spend_range, recency_range, mapping):
    ids = [cid for cid, name in mapping.items() if name in cluster_labels]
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


def build_cluster_scatter_plot(df, mapping, plot_type="2D", x_col=None, y_col=None, z_col=None):
    data = df.copy()
    data["Segment"] = data["Cluster"].map(mapping)
    hover = ["Pais", "Categoria_Favorita", "Canal_Principal",
             "Gasto_Total_USD", "Recencia_Dias", "Puntaje_Satisfaccion"]
    common = dict(color="Segment", hover_data=hover,
                  category_orders={"Segment": SEGMENTS},
                  color_discrete_sequence=px.colors.qualitative.Safe)
    if plot_type == "3D" and z_col:
        return px.scatter_3d(data, x=x_col, y=y_col, z=z_col, **common)
    return px.scatter(data, x=x_col, y=y_col, opacity=0.7, **common)
