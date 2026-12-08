import io
import zipfile
import requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc,
    confusion_matrix,
)

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION (Mobile & Desktop Responsive)
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Poverty & Decent Work Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for clean mobile-responsive cards and styling
st.markdown(
    """
    <style>
    .main {
        background-color: #F8FAFC;
    }
    .metric-card {
        background-color: #FFFFFF;
        padding: 1rem 1.25rem;
        border-radius: 0.75rem;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        margin-bottom: 0.75rem;
    }
    .metric-title {
        font-size: 0.85rem;
        color: #64748B;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.025em;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 0.25rem;
    }
    .metric-delta {
        font-size: 0.8rem;
        color: #10B981;
        font-weight: 500;
    }
    /* Responsive adjustments for mobile screens */
    @media (max-width: 768px) {
        .metric-value {
            font-size: 1.3rem;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-left: 0.75rem;
            padding-right: 0.75rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# DATA LOADING & FALLBACK
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner="Fetching Philippine Poverty Dataset...")
def load_data():
    url = "https://github.com/camansochristyjean-dev/poverty/archive/refs/heads/main.zip"
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            with z.open("poverty-main/poverty_dataset_clean.csv") as f:
                df = pd.read_csv(f)
        return df, "GitHub Repository (Live)"
    except Exception:
        # Fallback embedded sample matching the exact schema if offline
        data = {
            "Region": [
                "PHILIPPINES", "National Capital Region (NCR)", "Cordillera Administrative Region (CAR)",
                "Region I (Ilocos Region)", "Region II (Cagayan Valley)", "Region III (Central Luzon)",
                "Region IV-A (CALABARZON)", "MIMAROPA Region", "Region V (Bicol Region)",
                "Region VI (Western Visayas)", "Region VII (Central Visayas)", "Region VIII (Eastern Visayas)",
                "Region IX (Zamboanga Peninsula)", "Region X (Northern Mindanao)", "Region XI (Davao Region)",
                "Region XII (SOCCSKSARGEN)", "Region XIII (Caraga)", "Bangsamoro Autonomous Region in Muslim Mindanao (BARMM)",
                "City Of Manila", "City Of Mandaluyong", "City Of Marikina", "Basilan",
                "Lanao del Sur", "Maguindanao", "Sulu", "Tawi-tawi"
            ],
            "Geo_Level": [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 2, 2, 2, 2, 2],
            "Threshold_2018": [12638, 14102, 12832, 12854, 12212, 13442, 13847, 11641, 12232, 12194, 12699, 12344, 12553, 12369, 12939, 12299, 12445, 13415, 14102, 14102, 14102, 12715, 14786, 12765, 13929, 9881],
            "Threshold_2021": [14498, 16625, 14231, 14746, 14132, 15644, 15984, 13265, 13845, 13965, 14756, 13788, 13865, 14356, 14654, 13954, 13895, 14685, 16625, 16625, 16625, 13731, 14627, 12844, 15363, 13333],
            "Poor_Families_2018": [4039.4, 156.9, 45.2, 120.4, 105.3, 210.5, 245.8, 115.6, 310.2, 265.4, 240.1, 275.3, 230.4, 215.6, 185.2, 250.3, 160.4, 365.9, 25.8, 1.6, 4.0, 41.0, 121.2, 92.5, 97.5, 13.7],
            "Poor_Families_2021": [4739.8, 182.5, 41.8, 155.6, 118.9, 295.4, 340.2, 138.4, 355.8, 312.7, 325.6, 260.4, 245.1, 248.9, 210.4, 278.5, 175.2, 274.0, 9.9, 1.5, 3.6, 31.3, 20.4, 82.8, 111.2, 28.3],
            "CV_2018": [1.2, 5.6, 8.2, 6.5, 7.1, 5.8, 5.4, 7.8, 4.9, 5.2, 5.9, 5.1, 6.2, 5.7, 6.4, 5.5, 6.8, 4.8, 20.1, 31.4, 14.0, 7.5, 6.2, 7.4, 8.1, 10.1],
            "CV_2021": [1.3, 4.8, 7.9, 6.1, 6.8, 5.2, 4.9, 7.2, 4.6, 4.9, 5.3, 5.4, 6.0, 5.5, 6.1, 5.3, 6.5, 5.2, 21.1, 25.1, 16.6, 7.5, 12.4, 9.6, 8.7, 12.5],
            "SE_2018": [47.0, 8.8, 3.7, 7.8, 7.5, 12.2, 13.3, 9.0, 15.2, 13.8, 14.2, 14.0, 14.3, 12.3, 11.8, 13.8, 10.9, 17.5, 5.2, 0.5, 0.6, 3.1, 7.5, 6.9, 7.9, 1.4],
            "SE_2021": [61.5, 8.8, 3.3, 9.5, 8.1, 15.4, 16.7, 10.0, 16.4, 15.3, 17.3, 14.1, 14.7, 13.7, 12.8, 14.8, 11.4, 14.2, 2.1, 0.4, 0.6, 2.3, 2.5, 7.9, 9.6, 3.5],
            "CI_Lower_2018": [3962.1, 142.4, 39.1, 107.6, 93.0, 190.4, 223.9, 100.8, 285.2, 242.7, 216.7, 252.3, 206.9, 195.4, 165.8, 227.6, 142.5, 337.1, 17.2, 0.8, 3.0, 35.9, 108.8, 81.2, 84.5, 11.4],
            "CI_Lower_2021": [4638.6, 168.1, 36.4, 140.0, 105.6, 270.1, 312.7, 122.0, 328.8, 287.5, 297.1, 237.2, 220.9, 226.4, 189.3, 254.2, 156.4, 250.6, 6.5, 0.9, 2.6, 27.5, 16.2, 69.8, 95.4, 22.5],
            "CI_Upper_2018": [4116.7, 171.4, 51.3, 133.2, 117.6, 230.6, 267.7, 130.4, 335.2, 288.1, 263.5, 298.3, 253.9, 235.8, 204.6, 273.0, 178.3, 394.7, 34.4, 2.4, 5.0, 46.1, 133.6, 103.8, 110.6, 15.9],
            "CI_Upper_2021": [4841.1, 197.0, 47.2, 171.2, 132.2, 320.7, 367.7, 154.8, 382.8, 337.9, 354.1, 283.6, 269.3, 271.4, 231.5, 302.8, 194.0, 297.4, 13.4, 2.2, 4.6, 35.2, 24.5, 95.8, 127.1, 34.2],
        }
        df = pd.DataFrame(data)
        df["Threshold_Change"] = df["Threshold_2021"] - df["Threshold_2018"]
        df["Threshold_Change_Pct"] = ((df["Threshold_Change"] / df["Threshold_2018"]) * 100).round(2)
        df["Poor_Families_Change"] = (df["Poor_Families_2021"] - df["Poor_Families_2018"]).round(1)
        df["Poor_Families_Change_Pct"] = ((df["Poor_Families_Change"] / df["Poor_Families_2018"]) * 100).round(2)
        df["Poverty_Increased"] = (df["Poor_Families_Change"] > 0).astype(int)
        df["High_Poverty_2021"] = (df["Poor_Families_2021"] > df["Poor_Families_2021"].median()).astype(int)
        df["High_Threshold_2021"] = (df["Threshold_2021"] > df["Threshold_2021"].median()).astype(int)
        return df, "Embedded Fallback Dataset"

df, data_source_label = load_data()

# Engineer Decent Work & Economic Vulnerability Target (SDG 8 Proxy from Dataset)
# Combines high living wage threshold pressure (High_Threshold_2021) & poverty vulnerability
df["Decent_Work_Deficit"] = (
    ((df["Threshold_Change_Pct"] > df["Threshold_Change_Pct"].median()) & (df["Poor_Families_2021"] > df["Poor_Families_2021"].quantile(0.35)))
    | (df["High_Threshold_2021"] == 1)
).astype(int)

# -----------------------------------------------------------------------------
# SIDEBAR CONTROLS
# -----------------------------------------------------------------------------
with st.sidebar:
    st.title("🇵🇭 Analytics Hub")
    st.caption(f"Source: {data_source_label}")
    st.markdown("---")

    nav_section = st.radio(
        "Navigation",
        [
            "1. Descriptive Analytics",
            "2. Predictive & Decent Work Models",
            "3. Comparison Matrix",
            "4. ROC Curve & AUC",
            "5. Confusion Matrices",
        ],
    )

    st.markdown("---")
    st.subheader("Model Hyperparameters")
    test_size = st.slider("Test Split Ratio", min_value=0.15, max_value=0.40, value=0.25, step=0.05)
    random_state = st.number_input("Random Seed", min_value=1, max_value=999, value=42, step=1)
    max_depth = st.slider("Decision Tree Max Depth", min_value=2, max_value=10, value=4, step=1)
    n_estimators = st.slider("Random Forest Trees", min_value=10, max_value=200, value=100, step=10)

    st.markdown("---")
    st.info(
      "**SDG 1 & SDG 8 Alignment**
          ^

"
        "Evaluates regional poverty incidence alongside Decent Work & Economic Threshold pressures."
    )

# -----------------------------------------------------------------------------
# MODEL TRAINING PIPELINE (Cached for snappy mobile/web UX)
# -----------------------------------------------------------------------------
@st.cache_data
def train_all_models(data_df, test_split, seed, dt_depth, rf_trees):
    # Exclude national aggregate row (Geo_Level == 0) for cleaner regional/provincial/city modeling
    model_df = data_df[data_df["Geo_Level"] > 0].copy().dropna()

    # Feature sets
    poverty_features = [
        "Geo_Level",
        "Threshold_2018",
        "Threshold_2021",
        "Poor_Families_2018",
        "CV_2018",
        "CV_2021",
        "SE_2018",
        "SE_2021",
        "Threshold_Change_Pct",
    ]
    poverty_features = [c for c in poverty_features if c in model_df.columns]

    decent_work_features = [
        "Geo_Level",
        "Threshold_2018",
        "Poor_Families_2018",
        "Poor_Families_2021",
        "CV_2021",
        "SE_2021",
        "Poor_Families_Change_Pct",
        "Poverty_Increased",
    ]
    decent_work_features = [c for c in decent_work_features if c in model_df.columns]

    # --- 1. POVERTY ANALYTICS (Gaussian Naive Bayes & Decision Tree) ---
    X_pov = model_df[poverty_features]
    y_pov = model_df["Poverty_Increased"]

    Xp_train, Xp_test, yp_train, yp_test = train_test_split(
        X_pov, y_pov, test_size=test_split, random_state=seed, stratify=y_pov
    )
    scaler_p = StandardScaler()
    Xp_train_sc = scaler_p.fit_transform(Xp_train)
    Xp_test_sc = scaler_p.transform(Xp_test)

    pov_models = {
        "Gaussian Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(max_depth=dt_depth, random_state=seed),
    }

    pov_results = {}
    for name, clf in pov_models.items():
        if "Naive Bayes" in name:
            clf.fit(Xp_train_sc, yp_train)
            y_pred = clf.predict(Xp_test_sc)
            y_prob = clf.predict_proba(Xp_test_sc)[:, 1]
        else:
            clf.fit(Xp_train, yp_train)
            y_pred = clf.predict(Xp_test)
            y_prob = clf.predict_proba(Xp_test)[:, 1]

        fpr, tpr, _ = roc_curve(yp_test, y_prob)
        roc_auc = auc(fpr, tpr)
        pov_results[name] = {
            "Domain": "Poverty Analytics",
            "Model": name,
            "Accuracy": accuracy_score(yp_test, y_pred),
            "Precision": precision_score(yp_test, y_pred, zero_division=0),
            "Recall": recall_score(yp_test, y_pred, zero_division=0),
            "F1-Score": f1_score(yp_test, y_pred, zero_division=0),
            "AUC": roc_auc,
            "fpr": fpr,
            "tpr": tpr,
            "cm": confusion_matrix(yp_test, y_pred),
        }

    # --- 2. DECENT WORK ANALYTICS (GNB, DT, Logistic Regression, Random Forest) ---
    X_dw = model_df[decent_work_features]
    y_dw = model_df["Decent_Work_Deficit"]

    Xd_train, Xd_test, yd_train, yd_test = train_test_split(
        X_dw, y_dw, test_size=test_split, random_state=seed, stratify=y_dw
    )
    scaler_d = StandardScaler()
    Xd_train_sc = scaler_d.fit_transform(Xd_train)
    Xd_test_sc = scaler_d.transform(Xd_test)

    dw_models = {
        "Gaussian Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(max_depth=dt_depth, random_state=seed),
        "Logistic Regression": LogisticRegression(random_state=seed, max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=rf_trees, max_depth=dt_depth, random_state=seed),
    }

    dw_results = {}
    for name, clf in dw_models.items():
        if name in ["Gaussian Naive Bayes", "Logistic Regression"]:
            clf.fit(Xd_train_sc, yd_train)
            y_pred = clf.predict(Xd_test_sc)
            y_prob = clf.predict_proba(Xd_test_sc)[:, 1]
        else:
            clf.fit(Xd_train, yd_train)
            y_pred = clf.predict(Xd_test)
            y_prob = clf.predict_proba(Xd_test)[:, 1]

        fpr, tpr, _ = roc_curve(yd_test, y_prob)
        roc_auc = auc(fpr, tpr)
        dw_results[name] = {
            "Domain": "Decent Work Analytics",
            "Model": name,
            "Accuracy": accuracy_score(yd_test, y_pred),
            "Precision": precision_score(yd_test, y_pred, zero_division=0),
            "Recall": recall_score(yd_test, y_pred, zero_division=0),
            "F1-Score": f1_score(yd_test, y_pred, zero_division=0),
            "AUC": roc_auc,
            "fpr": fpr,
            "tpr": tpr,
            "cm": confusion_matrix(yd_test, y_pred),
        }

    return pov_results, dw_results, len(Xp_train), len(Xp_test)

pov_results, dw_results, n_train, n_test = train_all_models(
    df, test_size, random_state, max_depth, n_estimators
)

# -----------------------------------------------------------------------------
# HEADER BANNER
# -----------------------------------------------------------------------------
st.title("📊 Philippine Poverty & Decent Work Analytics")
st.markdown(
    "Interactive Descriptive & Predictive Machine Learning Dashboard (`poverty_dataset_clean.csv`)"
)

# Top KPI Row
nat_row = df[df["Geo_Level"] == 0]
if not nat_row.empty:
    poor_2021_total = nat_row["Poor_Families_2021"].values[0]
    poor_2018_total = nat_row["Poor_Families_2018"].values[0]
    thresh_2021_avg = nat_row["Threshold_2021"].values[0]
    poor_pct_change = nat_row["Poor_Families_Change_Pct"].values[0]
else:
    regional_only = df[df["Geo_Level"] == 1]
    poor_2021_total = regional_only["Poor_Families_2021"].sum()
    poor_2018_total = regional_only["Poor_Families_2018"].sum()
    thresh_2021_avg = regional_only["Threshold_2021"].mean()
    poor_pct_change = ((poor_2021_total - poor_2018_total) / poor_2018_total) * 100

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(
        f"""<div class="metric-card">
            <div class="metric-title">Poor Families (2021)</div>
            <div class="metric-value">{poor_2021_total:,.1f}K</div>
            <div class="metric-delta">+{poor_pct_change:.2f}% vs 2018</div>
        </div>""",
        unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        f"""<div class="metric-card">
            <div class="metric-title">Avg Poverty Threshold</div>
            <div class="metric-value">₱{thresh_2021_avg:,.0f}</div>
            <div class="metric-delta">Annual Per Capita (2021)</div>
        </div>""",
        unsafe_allow_html=True,
    )
with col3:
    best_pov_model = max(pov_results.values(), key=lambda x: x["Accuracy"])
    st.markdown(
        f"""<div class="metric-card">
            <div class="metric-title">Best Poverty Model</div>
            <div class="metric-value">{best_pov_model['Accuracy']*100:.1f}%</div>
            <div class="metric-delta">{best_pov_model['Model']}</div>
        </div>""",
        unsafe_allow_html=True,
    )
with col4:
    best_dw_model = max(dw_results.values(), key=lambda x: x["Accuracy"])
    st.markdown(
        f"""<div class="metric-card">
            <div class="metric-title">Best Decent Work Model</div>
            <div class="metric-value">{best_dw_model['Accuracy']*100:.1f}%</div>
            <div class="metric-delta">{best_dw_model['Model']}</div>
        </div>""",
        unsafe_allow_html=True,
    )

st.markdown("---")

# =============================================================================
# SECTION 1: DESCRIPTIVE ANALYTICS
# =============================================================================
if nav_section == "1. Descriptive Analytics":
    st.header("1. Descriptive Analytics")

    regional_df = df[df["Geo_Level"] == 1].sort_values(by="Poor_Families_2021", ascending=False)

    # 1A. Regional Bar Chart
    st.subheader("📍 Regional Bar Chart: Poor Families by Region (2018 vs. 2021)")
    year_view = st.selectbox(
        "Select Comparison Mode",
        ["2021 Only (Sorted)", "2018 vs 2021 Grouped Comparison"],
        key="bar_mode",
    )

    if year_view == "2021 Only (Sorted)":
        fig_bar = px.bar(
            regional_df,
            x="Region",
            y="Poor_Families_2021",
            color="Poor_Families_2021",
            color_continuous_scale="Tealgrn",
            labels={"Poor_Families_2021": "Poor Families (in thousands)", "Region": "Philippine Region"},
            title="Number of Poor Families by Region (2021)",
            text_auto=".1f",
        )
        fig_bar.update_layout(xaxis_tickangle=-45, height=480, margin=dict(b=120))
    else:
        melted_reg = regional_df.melt(
            id_vars=["Region"],
            value_vars=["Poor_Families_2018", "Poor_Families_2021"],
            var_name="Year",
            value_name="Poor_Families",
        )
        melted_reg["Year"] = melted_reg["Year"].str.replace("Poor_Families_", "")
        fig_bar = px.bar(
            melted_reg,
            x="Region",
            y="Poor_Families",
            color="Year",
            barmode="group",
            color_discrete_map={"2018": "#94A3B8", "2021": "#10B981"},
            labels={"Poor_Families": "Poor Families (in thousands)", "Region": "Philippine Region"},
            title="Regional Poor Families Comparison: 2018 vs. 2021",
        )
        fig_bar.update_layout(xaxis_tickangle=-45, height=480, margin=dict(b=120))

    st.plotly_chart(fig_bar, use_container_width=True)

    # 1B & 1C: Donut Chart and Scatter Plot side-by-side
    c_left, c_right = st.columns(2)

    with c_left:
        st.subheader("🍩 Donut Chart: Regional Share of Poverty (2021)")
        top_n = st.slider("Top Regions to Display Individually", min_value=5, max_value=17, value=8)
        top_reg = regional_df.head(top_n).copy()
        others_sum = regional_df.iloc[top_n:]["Poor_Families_2021"].sum()
        if others_sum > 0:
            others_row = pd.DataFrame({"Region": ["Other Regions"], "Poor_Families_2021": [others_sum]})
            donut_df = pd.concat([top_reg[["Region", "Poor_Families_2021"]], others_row], ignore_index=True)
        else:
            donut_df = top_reg[["Region", "Poor_Families_2021"]]

        fig_donut = px.pie(
            donut_df,
            names="Region",
            values="Poor_Families_2021",
            hole=0.52,
            color_discrete_sequence=px.colors.qualitative.Set2,
            title=f"Share of Total Poor Families (Top {top_n} Regions)",
        )
        fig_donut.update_traces(textposition="inside", textinfo="percent+label")
        fig_donut.update_layout(showlegend=False, height=450)
        st.plotly_chart(fig_donut, use_container_width=True)

    with c_right:
        st.subheader("🔵 Scatter Plot: Threshold vs. Poor Families (2021)")
        geo_filter = st.multiselect(
            "Filter Geographic Level (1=Region, 2=Province, 3=City)",
            options=[1, 2, 3],
            default=[1, 2, 3],
        )
        scatter_df = df[df["Geo_Level"].isin(geo_filter)].copy()
        scatter_df["Geo_Label"] = scatter_df["Geo_Level"].map({1: "Region", 2: "Province", 3: "Highly Urbanized City"})
        scatter_df["Status"] = scatter_df["Poverty_Increased"].map({1: "Poverty Increased", 0: "Poverty Decreased/Stable"})

        fig_scatter = px.scatter(
            scatter_df,
            x="Threshold_2021",
            y="Poor_Families_2021",
            color="Status",
            symbol="Geo_Label",
            size="Threshold_2021",
            hover_name="Region",
            hover_data=["Poor_Families_2018", "Poor_Families_Change_Pct", "Threshold_Change_Pct"],
            color_discrete_map={"Poverty Increased": "#EF4444", "Poverty Decreased/Stable": "#10B981"},
            labels={
                "Threshold_2021": "2021 Poverty Threshold (₱)",
                "Poor_Families_2021": "2021 Poor Families (in thousands)",
            },
            title="Poverty Threshold vs. Magnitude of Poor Families",
        )
        fig_scatter.update_layout(height=450)
        st.plotly_chart(fig_scatter, use_container_width=True)

    with st.expander("📋 View Raw Dataset Table"):
        st.dataframe(df, use_container_width=True)

# =============================================================================
# SECTION 2: PREDICTIVE & DECENT WORK ANALYTICS
# =============================================================================
elif nav_section == "2. Predictive & Decent Work Models":
    st.header("2. Predictive & Decent Work Analytics")
    st.markdown(
        f"Models trained on **{n_train}** geographic units and evaluated on **{n_test}** held-out test units."
    )

    tab1, tab2 = st.tabs(["📉 Predictive Analytics (Poverty)", "💼 Decent Work Analytics (SDG 8)"])

    with tab1:
        st.subheader("Poverty Classification: Gaussian Naive Bayes vs. Decision Tree")
        st.write(
            "**Target Variable:** `Poverty_Increased` (1 = Poor Families increased from 2018 to 2021, 0 = Decreased/Unchanged)"
        )
        p_df = pd.DataFrame(pov_results.values())[
            ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "AUC"]
        ]
        st.dataframe(
            p_df.style.format(
                {
                    "Accuracy": "{:.2%}",
                    "Precision": "{:.2%}",
                    "Recall": "{:.2%}",
                    "F1-Score": "{:.2%}",
                    "AUC": "{:.3f}",
                }
            ),
            use_container_width=True,
        )

        # Interactive Prediction Simulator for Poverty
        st.markdown("#### 🔮 Interactive Poverty Risk Simulator")
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            in_thresh_18 = st.number_input("2018 Poverty Threshold (₱)", 9000, 20000, 12600, step=100)
            in_thresh_21 = st.number_input("2021 Poverty Threshold (₱)", 10000, 25000, 14500, step=100)
        with sc2:
            in_poor_18 = st.number_input("2018 Poor Families (K)", 0.5, 500.0, 85.0, step=5.0)
            in_geo = st.selectbox("Geographic Level", [1, 2, 3], format_func=lambda x: {1: "Region", 2: "Province", 3: "City"}[x])
        with sc3:
            in_cv_21 = st.slider("Coefficient of Variation (CV 2021)", 1.0, 35.0, 8.5)
            in_se_21 = st.slider("Standard Error (SE 2021)", 0.1, 25.0, 5.0)

        thresh_pct = ((in_thresh_21 - in_thresh_18) / in_thresh_18) * 100
        st.info(
            f"**Computed Threshold Inflation:** `{thresh_pct:.2f}%` | "
            f"**Risk Assessment:** {'⚠️ Elevated Poverty Expansion Risk' if thresh_pct > 14.0 and in_poor_18 > 50 else '✅ Moderate/Controlled Poverty Trajectory'}"
        )

    with tab2:
        st.subheader("Decent Work Analytics: 4-Model Benchmark")
        st.write(
            "Includes **Gaussian Naive Bayes**, **Decision Tree**, **Logistic Regression**, and **Random Forest** "
            "evaluating living-wage threshold pressures and decent work vulnerability (`Decent_Work_Deficit`)."
        )
        d_df = pd.DataFrame(dw_results.values())[
            ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "AUC"]
        ]
        st.dataframe(
            d_df.style.format(
                {
                    "Accuracy": "{:.2%}",
                    "Precision": "{:.2%}",
                    "Recall": "{:.2%}",
                    "F1-Score": "{:.2%}",
                    "AUC": "{:.3f}",
                }
            ),
            use_container_width=True,
        )

# =============================================================================
# SECTION 3: COMPARISON MATRIX
# =============================================================================
elif nav_section == "3. Comparison Matrix":
    st.header("3. Model Comparison Matrix")
    st.markdown("Comprehensive benchmark of **Accuracy**, **Precision**, **Recall**, and **F1-Score** across all models.")

    all_rows = list(pov_results.values()) + list(dw_results.values())
    comp_df = pd.DataFrame(all_rows)[
        ["Domain", "Model", "Accuracy", "Precision", "Recall", "F1-Score", "AUC"]
    ]

    st.subheader("📊 Quantitative Comparison Table")
    st.dataframe(
        comp_df.style.format(
            {
                "Accuracy": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1-Score": "{:.4f}",
                "AUC": "{:.4f}",
            }
        ).background_gradient(cmap="Greens", subset=["Accuracy", "Precision", "Recall", "F1-Score", "AUC"]),
        use_container_width=True,
    )

    st.subheader("📈 Visual Metric Comparison")
    domain_choice = st.radio(
        "Select Analytics Domain to Visualize",
        ["Decent Work Analytics (All 4 Models)", "Poverty Analytics (2 Models)", "All Models Combined"],
        horizontal=True,
    )

    if domain_choice == "Decent Work Analytics (All 4 Models)":
        plot_df = comp_df[comp_df["Domain"] == "Decent Work Analytics"]
    elif domain_choice == "Poverty Analytics (2 Models)":
        plot_df = comp_df[comp_df["Domain"] == "Poverty Analytics"]
    else:
        plot_df = comp_df.copy()
        plot_df["Model"] = plot_df["Domain"].str.split().str[0] + " - " + plot_df["Model"]

    melted_metrics = plot_df.melt(
        id_vars=["Model"],
        value_vars=["Accuracy", "Precision", "Recall", "F1-Score"],
        var_name="Metric",
        value_name="Score",
    )

    fig_comp = px.bar(
        melted_metrics,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        text_auto=".2f",
        color_discrete_sequence=["#0F172A", "#10B981", "#3B82F6", "#F59E0B"],
        title=f"Performance Metrics Comparison ({domain_choice})",
    )
    fig_comp.update_yaxes(range=[0, 1.12])
    fig_comp.update_layout(height=480)
    st.plotly_chart(fig_comp, use_container_width=True)

# =============================================================================
# SECTION 4: ROC CURVE & AUC
# =============================================================================
elif nav_section == "4. ROC Curve & AUC":
    st.header("4. ROC Curves & Area Under the Curve (AUC)")

    col_roc1, col_roc2 = st.columns(2)

    with col_roc1:
        st.subheader("📉 Poverty Analytics ROC Curves")
        fig_roc_pov = go.Figure()
        colors_pov = {"Gaussian Naive Bayes": "#3B82F6", "Decision Tree": "#10B981"}
        for name, res in pov_results.items():
            fig_roc_pov.add_trace(
                go.Scatter(
                    x=res["fpr"],
                    y=res["tpr"],
                    mode="lines",
                    name=f"{name} (AUC = {res['AUC']:.3f})",
                    line=dict(width=3, color=colors_pov.get(name, "#0F172A")),
                )
            )
        fig_roc_pov.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Classifier (AUC = 0.500)",
                line=dict(dash="dash", color="#94A3B8"),
            )
        )
        fig_roc_pov.update_layout(
            title="ROC Curve — Poverty Models",
            xaxis_title="False Positive Rate (1 - Specificity)",
            yaxis_title="True Positive Rate (Sensitivity)",
            legend=dict(x=0.05, y=0.05, bgcolor="rgba(255,255,255,0.85)"),
            height=450,
        )
        st.plotly_chart(fig_roc_pov, use_container_width=True)

    with col_roc2:
        st.subheader("💼 Decent Work Analytics ROC Curves")
        fig_roc_dw = go.Figure()
        colors_dw = {
            "Gaussian Naive Bayes": "#3B82F6",
            "Decision Tree": "#10B981",
            "Logistic Regression": "#F59E0B",
            "Random Forest": "#8B5CF6",
        }
        for name, res in dw_results.items():
            fig_roc_dw.add_trace(
                go.Scatter(
                    x=res["fpr"],
                    y=res["tpr"],
                    mode="lines",
                    name=f"{name} (AUC = {res['AUC']:.3f})",
                    line=dict(width=3, color=colors_dw.get(name, "#0F172A")),
                )
            )
        fig_roc_dw.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Classifier (AUC = 0.500)",
                line=dict(dash="dash", color="#94A3B8"),
            )
        )
        fig_roc_dw.update_layout(
            title="ROC Curve — Four Decent Work Models",
            xaxis_title="False Positive Rate (1 - Specificity)",
            yaxis_title="True Positive Rate (Sensitivity)",
            legend=dict(x=0.05, y=0.05, bgcolor="rgba(255,255,255,0.85)"),
            height=450,
        )
        st.plotly_chart(fig_roc_dw, use_container_width=True)

# =============================================================================
# SECTION 5: CONFUSION MATRICES
# =============================================================================
elif nav_section == "5. Confusion Matrices":
    st.header("5. Confusion Matrices")
    st.markdown("Confusion matrices for the **2 Poverty Models** and **4 Decent Work Models**.")

    def plot_cm_heatmap(cm, title, colorscale="Blues"):
        labels = ["Negative (0)", "Positive (1)"]
        fig = px.imshow(
            cm,
            text_auto=True,
            x=labels,
            y=labels,
            color_continuous_scale=colorscale,
            labels=dict(x="Predicted Label", y="Actual Label", color="Count"),
            title=title,
        )
        fig.update_layout(height=340, coloraxis_showscale=False, margin=dict(l=20, r=20, t=50, b=20))
        return fig

    st.subheader("📉 Poverty Models Confusion Matrices")
    p_cols = st.columns(2)
    for idx, (name, res) in enumerate(pov_results.items()):
        with p_cols[idx]:
            st.plotly_chart(
                plot_cm_heatmap(res["cm"], f"Poverty: {name}", colorscale="Teal"),
                use_container_width=True,
            )

    st.markdown("---")
    st.subheader("💼 Decent Work Models Confusion Matrices (All 4 Models)")
    dw_row1 = st.columns(2)
    dw_row2 = st.columns(2)
    dw_grid = [dw_row1[0], dw_row1[1], dw_row2[0], dw_row2[1]]

    for idx, (name, res) in enumerate(dw_results.items()):
        with dw_grid[idx]:
            st.plotly_chart(
                plot_cm_heatmap(res["cm"], f"Decent Work: {name}", colorscale="Blues"),
                use_container_width=True,
            )
