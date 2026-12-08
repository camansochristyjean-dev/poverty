import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import requests
import io
import zipfile

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix
)

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Philippines Poverty Analytics & ML Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# Data Loading (Local fallback + GitHub Repo Sync)
# ---------------------------------------------------------
@st.cache_data
def load_data():
    local_paths = [
        "poverty_dataset_clean.csv",
        "poverty-main/poverty_dataset_clean.csv"
    ]
    for path in local_paths:
        if os.path.exists(path):
            return pd.read_csv(path)
    
    # Fetch directly from the GitHub repository used in Colab
    url = "https://github.com/camansochristyjean-dev/poverty/archive/refs/heads/main.zip"
    response = requests.get(url, timeout=15)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        with z.open("poverty-main/poverty_dataset_clean.csv") as f:
            return pd.read_csv(f)

import os
try:
    df = load_data()
except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()

# Map Geo_Level codes to human-readable labels
geo_map = {
    0: "National (Philippines)",
    1: "Region",
    2: "Province",
    3: "City / Municipality"
}
df["Geo_Label"] = df["Geo_Level"].map(geo_map).fillna("Other")

# ---------------------------------------------------------
# Sidebar Navigation & Filters
# ---------------------------------------------------------
st.sidebar.title("📊 Navigation")
page = st.sidebar.radio(
    "Select Module:",
    [
        "1. Descriptive Analytics",
        "2. Predictive Analytics (ML Simulator)",
        "3. Model Comparison Matrix & ROC Curve"
    ]
)

st.sidebar.markdown("---")
st.sidebar.subheader("Global Dataset Overview")
st.sidebar.write(f"**Total Records:** {len(df)}")
st.sidebar.write(f"**Features:** {df.shape[1] - 1}")
st.sidebar.info("Dataset sourced from PSA Poverty Statistics (2018 vs 2021) via GitHub Colab workflow.")

# =========================================================
# MODULE 1: DESCRIPTIVE ANALYTICS
# =========================================================
if page == "1. Descriptive Analytics":
    st.title("📈 Descriptive Analytics: Philippine Poverty Statistics (2018 vs. 2021)")
    st.markdown("Explore regional and provincial poverty thresholds, poor family counts, confidence intervals, and percentage shifts.")

    # Filter by Geographic Level
    selected_levels = st.multiselect(
        "Filter by Geographic Level:",
        options=sorted(df["Geo_Level"].unique()),
        default=[1],
        format_func=lambda x: f"{x} - {geo_map.get(x, 'Other')}"
    )

    filtered_df = df[df["Geo_Level"].isin(selected_levels)] if selected_levels else df.copy()

    # KPI Summary Metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Selected Locations", len(filtered_df))
    col2.metric("Avg Threshold 2021 (₱)", f"₱{filtered_df['Threshold_2021'].mean():,.0f}")
    col3.metric("Total Poor Families 2021 (k)", f"{filtered_df['Poor_Families_2021'].sum():,.1f}")
    pct_inc = (filtered_df["Poverty_Increased"].mean() * 100) if len(filtered_df) > 0 else 0
    col4.metric("% Areas w/ Poverty Increase", f"{pct_inc:.1f}%")

    st.markdown("---")

    # Bar Chart replicating and enhancing the Colab plot
    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        st.subheader("Poor Families by Location (2021)")
        top_n = st.slider("Top N Locations to Display:", min_value=5, max_value=min(50, max(5, len(filtered_df))), value=min(17, max(5, len(filtered_df))))
        sorted_poor = filtered_df.sort_values(by="Poor_Families_2021", ascending=False).head(top_n)

        fig1, ax1 = plt.subplots(figsize=(10, 6))
        sns.barplot(data=sorted_poor, x="Region", y="Poor_Families_2021", color="steelblue", ax=ax1)
        ax1.set_title("Number of Poor Families (2021)", fontsize=13, fontweight="bold")
        ax1.set_xlabel("Location / Region")
        ax1.set_ylabel("Poor Families (in thousands)")
        plt.xticks(rotation=45, ha="right")
        ax1.grid(axis="y", linestyle="--", alpha=0.6)
        plt.tight_layout()
        st.pyplot(fig1)

    with col_chart2:
        st.subheader("Poverty Threshold Comparison (2018 vs. 2021)")
        sorted_thresh = filtered_df.sort_values(by="Threshold_2021", ascending=False).head(top_n)
        melted_thresh = sorted_thresh.melt(
            id_vars="Region",
            value_vars=["Threshold_2018", "Threshold_2021"],
            var_name="Year",
            value_name="Threshold"
        )
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        sns.barplot(data=melted_thresh, x="Region", y="Threshold", hue="Year", palette=["#7f8c8d", "#2ecc71"], ax=ax2)
        ax2.set_title("Annual Per Capita Poverty Threshold (2018 vs 2021)", fontsize=13, fontweight="bold")
        ax2.set_xlabel("Location / Region")
        ax2.set_ylabel("Threshold (PHP)")
        plt.xticks(rotation=45, ha="right")
        ax2.grid(axis="y", linestyle="--", alpha=0.6)
        plt.tight_layout()
        st.pyplot(fig2)

    # Correlation Heatmap & Distribution
    st.markdown("---")
    col_corr, col_stats = st.columns([1.2, 1])

    with col_corr:
        st.subheader("Feature Correlation Matrix")
        num_cols = [
            "Threshold_2018", "Threshold_2021", "Poor_Families_2018", "Poor_Families_2021",
            "CV_2018", "CV_2021", "Threshold_Change_Pct", "Poor_Families_Change_Pct"
        ]
        fig3, ax3 = plt.subplots(figsize=(8, 6))
        sns.heatmap(filtered_df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5, ax=ax3)
        ax3.set_title("Correlation Heatmap of Poverty Indicators", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig3)

    with col_stats:
        st.subheader("Summary Statistics")
        st.dataframe(filtered_df[num_cols].describe().T.style.format("{:.2f}"), height=420)

    st.subheader("Filtered Dataset Explorer")
    st.dataframe(filtered_df.drop(columns=["Geo_Label"]), use_container_width=True)

# =========================================================
# HELPER: MODEL TRAINING PIPELINE
# =========================================================
@st.cache_resource
def train_models(data, target_col, feature_cols, test_size, random_state):
    X = data[feature_cols].copy()
    y = data[target_col].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(random_state=random_state, max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=random_state),
        "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
        "Support Vector Machine (SVC)": SVC(probability=True, random_state=random_state),
        "K-Nearest Neighbors (KNN)": KNeighborsClassifier(n_neighbors=5)
    }

    results = []
    trained_models = {}
    roc_data = {}
    cm_data = {}

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob)

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred)

        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1,
            "ROC-AUC": auc
        })
        trained_models[name] = model
        roc_data[name] = (fpr, tpr, auc)
        cm_data[name] = cm

    results_df = pd.DataFrame(results).sort_values(by="ROC-AUC", ascending=False).reset_index(drop=True)
    return results_df, trained_models, scaler, roc_data, cm_data, X_test, y_test

# Default non-leaking predictor features
default_features = [
    "Geo_Level", "Threshold_2018", "Threshold_2021",
    "Poor_Families_2018", "CV_2018", "SE_2018",
    "Threshold_Change", "Threshold_Change_Pct"
]

# =========================================================
# MODULE 2: PREDICTIVE ANALYTICS (ML SIMULATOR)
# =========================================================
if page == "2. Predictive Analytics (ML Simulator)":
    st.title("🤖 Predictive Analytics & Interactive Risk Simulator")
    st.markdown("Train classification models on Philippine poverty indicators and simulate predictions for custom regional scenarios.")

    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
    with col_cfg1:
        target_col = st.selectbox(
            "Select Target Variable:",
            options=["Poverty_Increased", "High_Poverty_2021", "High_Threshold_2021"],
            index=0
        )
    with col_cfg2:
        test_size = st.slider("Test Split Size:", min_value=0.15, max_value=0.40, value=0.25, step=0.05)
    with col_cfg3:
        random_state = st.number_input("Random Seed:", min_value=0, max_value=999, value=42)

    selected_features = st.multiselect(
        "Select Predictor Features (avoid target leakage):",
        options=[c for c in df.select_dtypes(include=[np.number]).columns if c not in ["Poverty_Increased", "High_Poverty_2021", "High_Threshold_2021"]],
        default=default_features
    )

    if len(selected_features) < 2:
        st.warning("Please select at least 2 predictor features.")
        st.stop()

    results_df, trained_models, scaler, roc_data, cm_data, X_test, y_test = train_models(
        df, target_col, selected_features, test_size, random_state
    )

    st.success(f"Models trained successfully on **{target_col}**! Top performing model by ROC-AUC: **{results_df.iloc[0]['Model']}** ({results_df.iloc[0]['ROC-AUC']:.3f})")

    # Feature Importance (Random Forest)
    st.subheader("Feature Importance (Random Forest)")
    rf_model = trained_models["Random Forest"]
    imp_df = pd.DataFrame({
        "Feature": selected_features,
        "Importance": rf_model.feature_importances_
    }).sort_values(by="Importance", ascending=True)

    fig_imp, ax_imp = plt.subplots(figsize=(9, 4))
    ax_imp.barh(imp_df["Feature"], imp_df["Importance"], color="teal")
    ax_imp.set_xlabel("Relative Importance")
    ax_imp.set_title(f"Feature Importance for Predicting {target_col}", fontweight="bold")
    ax_imp.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    st.pyplot(fig_imp)

    # Interactive Prediction Simulator
    st.markdown("---")
    st.subheader("🎯 Interactive Scenario Simulator")
    st.markdown("Adjust the input values below to predict the probability for a hypothetical region or province:")

    sim_cols = st.columns(4)
    input_vals = {}
    for idx, feat in enumerate(selected_features):
        col_min = float(df[feat].min())
        col_max = float(df[feat].max())
        col_med = float(df[feat].median())
        with sim_cols[idx % 4]:
            if feat == "Geo_Level":
                input_vals[feat] = st.selectbox("Geo_Level", options=[0, 1, 2, 3], index=2)
            else:
                input_vals[feat] = st.number_input(
                    feat,
                    min_value=col_min - abs(col_min)*0.5,
                    max_value=col_max + abs(col_max)*0.5,
                    value=col_med
                )

    chosen_model_name = st.selectbox("Select Model for Inference:", options=list(trained_models.keys()))
    input_df = pd.DataFrame([input_vals])[selected_features]
    input_scaled = scaler.transform(input_df)

    pred_class = trained_models[chosen_model_name].predict(input_scaled)[0]
    pred_prob = trained_models[chosen_model_name].predict_proba(input_scaled)[0][1]

    res_col1, res_col2 = st.columns(2)
    res_col1.metric("Predicted Outcome", f"Positive (1) - {target_col}" if pred_class == 1 else f"Negative (0) - Not {target_col}")
    res_col2.metric("Predicted Probability (Class 1)", f"{pred_prob * 100:.2f}%")

# =========================================================
# MODULE 3: COMPARISON MATRIX & ROC CURVE MATRIX
# =========================================================
if page == "3. Model Comparison Matrix & ROC Curve":
    st.title("⚖️ Model Comparison Matrix & ROC Curve Matrix")
    st.markdown("Evaluate and compare classification algorithms across Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrices.")

    col_m1, col_m2, col_m3 = st.columns(3)
    with col_m1:
        target_col = st.selectbox(
            "Target Variable:",
            options=["Poverty_Increased", "High_Poverty_2021", "High_Threshold_2021"],
            index=0
        )
    with col_m2:
        test_size = st.slider("Test Split Ratio:", min_value=0.15, max_value=0.40, value=0.25, step=0.05)
    with col_m3:
        random_state = st.number_input("Seed:", min_value=0, max_value=999, value=42)

    results_df, trained_models, scaler, roc_data, cm_data, X_test, y_test = train_models(
        df, target_col, default_features, test_size, random_state
    )

    # 1. Comparison Matrix Table
    st.subheader("1. Model Performance Comparison Matrix")
    styled_table = (
        results_df.style
        .format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1-Score": "{:.2%}",
            "ROC-AUC": "{:.4f}"
        })
        .background_gradient(cmap="Blues", subset=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"])
    )
    st.dataframe(styled_table, use_container_width=True)

    # Visual Metric Comparison Bar Chart
    melted_res = results_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig_comp, ax_comp = plt.subplots(figsize=(11, 4.5))
    sns.barplot(data=melted_res, x="Model", y="Score", hue="Metric", palette="viridis", ax=ax_comp)
    ax_comp.set_ylim(0, 1.08)
    ax_comp.set_title(f"Comparison of Evaluation Metrics across Models ({target_col})", fontweight="bold")
    ax_comp.grid(axis="y", linestyle="--", alpha=0.5)
    plt.xticks(rotation=15)
    plt.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout()
    st.pyplot(fig_comp)

    st.markdown("---")

    # 2. Combined ROC Curve & Individual ROC Matrix
    st.subheader("2. ROC Curve Comparison & Individual ROC Matrix")
    col_roc1, col_roc2 = st.columns([1.1, 1.4])

    with col_roc1:
        st.markdown("**Overlay ROC Curve (All Models)**")
        fig_roc, ax_roc = plt.subplots(figsize=(7, 6))
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
        for (name, (fpr, tpr, auc)), color in zip(roc_data.items(), colors):
            ax_roc.plot(fpr, tpr, lw=2.2, color=color, label=f"{name} (AUC = {auc:.3f})")
        ax_roc.plot([0, 1], [0, 1], color="navy", lw=1.5, linestyle="--", label="Random Guess (AUC = 0.500)")
        ax_roc.set_xlim([0.0, 1.0])
        ax_roc.set_ylim([0.0, 1.05])
        ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
        ax_roc.set_ylabel("True Positive Rate (Sensitivity)")
        ax_roc.set_title("Receiver Operating Characteristic (ROC) Curves", fontweight="bold")
        ax_roc.legend(loc="lower right", fontsize=9)
        ax_roc.grid(alpha=0.4)
        plt.tight_layout()
        st.pyplot(fig_roc)

    with col_roc2:
        st.markdown("**ROC Curve Matrix (Per-Model Subplots)**")
        fig_roc_grid, axes_roc = plt.subplots(2, 3, figsize=(11, 7))
        axes_roc = axes_roc.flatten()
        for idx, ((name, (fpr, tpr, auc)), color) in enumerate(zip(roc_data.items(), colors)):
            ax = axes_roc[idx]
            ax.plot(fpr, tpr, color=color, lw=2, label=f"AUC = {auc:.3f}")
            ax.fill_between(fpr, tpr, alpha=0.15, color=color)
            ax.plot([0, 1], [0, 1], "k--", lw=1)
            ax.set_title(name, fontsize=10, fontweight="bold")
            ax.set_xlabel("FPR", fontsize=8)
            ax.set_ylabel("TPR", fontsize=8)
            ax.legend(loc="lower right", fontsize=8)
            ax.grid(alpha=0.3)
        axes_roc[-1].axis("off")
        plt.tight_layout()
        st.pyplot(fig_roc_grid)

    st.markdown("---")

    # 3. Confusion Matrix Grid
    st.subheader("3. Confusion Matrix Grid (All Classifiers)")
    fig_cm, axes_cm = plt.subplots(1, 5, figsize=(18, 3.6))
    for idx, (name, cm) in enumerate(cm_data.items()):
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes_cm[idx],
            xticklabels=["Pred 0", "Pred 1"], yticklabels=["Actual 0", "Actual 1"]
        )
        axes_cm[idx].set_title(name, fontsize=10, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig_cm)
