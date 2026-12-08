import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay
)

# Paths
DATA_PATH = os.path.join("..", "data", "Integrated_Survey_on_Labor_and_Employment_Cleaned.csv")
MODEL_DIR = "models"
OUTPUT_DIR = "outputs"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Load & Clean Dataset
df = pd.read_csv(DATA_PATH)
df["Salary_Num"] = df["Monthly_Salary_PHP"].astype(str).str.replace(",", "").astype(float)
region_map = {i: f"Region/City {i}" for i in range(1, 11)}
df["Region_Name"] = df["City_Municipality"].map(region_map)

# 2. Engineer Target Variables (Poverty + 4 Decent Work Pillars)
df["Target_Poverty"] = (df["Salary_Num"] < 15000).astype(int)
df["DW_Fair_Income"] = (df["Salary_Num"] >= 15000).astype(int)
df["DW_Social_Protection"] = (df["With_SSS_PhilHealth_PagIBIG"] == "Yes").astype(int)
df["DW_Decent_Hours"] = (df["Hours_Worked_Per_Week"] <= 48).astype(int)
df["DW_Training"] = (df["Received_Training"] == "Yes").astype(int)

# 3. Descriptive Analytics Plots
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

regional_avg = df.groupby("Region_Name")["Salary_Num"].mean().sort_values(ascending=False)
sns.barplot(x=regional_avg.values, y=regional_avg.index, hue=regional_avg.index, palette="viridis", legend=False, ax=axes[0])
axes[0].set_title("Average Monthly Salary (PHP) by Region/City", fontweight="bold")
axes[0].set_xlabel("Average Salary (PHP)")
axes[0].set_ylabel("City / Municipality")

emp_counts = df["Employment_Status"].value_counts()
axes[1].pie(
    emp_counts.values, labels=emp_counts.index, autopct="%1.1f%%",
    startangle=140, pctdistance=0.80, colors=sns.color_palette("Set2")
)
axes[1].add_artist(plt.Circle((0, 0), 0.60, fc="white"))
axes[1].set_title("Employment Status Breakdown (Donut Chart)", fontweight="bold")

sns.scatterplot(
    data=df, x="Hours_Worked_Per_Week", y="Salary_Num",
    hue="Sex", style="With_SSS_PhilHealth_PagIBIG", s=80, alpha=0.8, ax=axes[2]
)
axes[2].set_title("Salary vs. Weekly Hours Worked", fontweight="bold")
axes[2].set_xlabel("Hours Worked Per Week")
axes[2].set_ylabel("Monthly Salary (PHP)")
axes[2].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "descriptive_analytics.png"), dpi=150)
plt.close()

# 4. Predictive Analytics Pipeline
feature_cols = [
    "Age", "Sex", "City_Municipality", "Industry", "Occupation",
    "Educational_Attainment", "Employment_Status", "Hours_Worked_Per_Week"
]

X_raw = df[feature_cols].copy()
encoders = {}
for col in ["Sex", "Industry", "Occupation", "Educational_Attainment", "Employment_Status"]:
    le = LabelEncoder()
    X_raw[col] = le.fit_transform(X_raw[col].astype(str))
    encoders[col] = le

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.joblib"))
joblib.dump(encoders, os.path.join(MODEL_DIR, "encoders.joblib"))

models = {
    "Gaussian Naive Bayes": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
}

targets = {
    "poverty": ("Poverty Prediction", "Target_Poverty"),
    "fair_income": ("DW1: Fair Income", "DW_Fair_Income"),
    "social_protection": ("DW2: Social Protection", "DW_Social_Protection"),
    "decent_hours": ("DW3: Decent Hours", "DW_Decent_Hours"),
    "training": ("DW4: Skill Training", "DW_Training")
}

results_list = []
fig_roc, axes_roc = plt.subplots(1, 5, figsize=(24, 4.5))
fig_cm, axes_cm = plt.subplots(1, 5, figsize=(24, 4.5))

for idx, (key, (target_label, target_col)) in enumerate(targets.items()):
    y = df[target_col]
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.25, random_state=42, stratify=y
    )
    
    best_f1 = -1.0
    best_model = None
    best_cm = None
    best_model_name = ""

    for model_name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        
        results_list.append({
            "Target Domain": target_label,
            "Algorithm": model_name,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-Score": round(f1, 4),
            "ROC-AUC": round(roc_auc, 4)
        })
        
        axes_roc[idx].plot(fpr, tpr, lw=2, label=f"{model_name} (AUC={roc_auc:.2f})")
        
        if f1 >= best_f1:
            best_f1 = f1
            best_model = model
            best_cm = confusion_matrix(y_test, y_pred)
            best_model_name = model_name

    # Save best model for API inference
    joblib.dump(best_model, os.path.join(MODEL_DIR, f"best_{key}.joblib"))

    axes_roc[idx].plot([0, 1], [0, 1], "k--", lw=1)
    axes_roc[idx].set_title(f"ROC: {target_label}", fontweight="bold", fontsize=10)
    axes_roc[idx].set_xlabel("False Positive Rate")
    axes_roc[idx].set_ylabel("True Positive Rate")
    axes_roc[idx].legend(loc="lower right", fontsize=7.5)

    disp = ConfusionMatrixDisplay(confusion_matrix=best_cm)
    disp.plot(ax=axes_cm[idx], colorbar=False, cmap="Blues")
    axes_cm[idx].set_title(f"{target_label}\n({best_model_name})", fontweight="bold", fontsize=9.5)

fig_roc.tight_layout()
fig_roc.savefig(os.path.join(OUTPUT_DIR, "roc_curves.png"), dpi=150)
plt.close(fig_roc)

fig_cm.tight_layout()
fig_cm.savefig(os.path.join(OUTPUT_DIR, "confusion_matrices.png"), dpi=150)
plt.close(fig_cm)

comparison_df = pd.DataFrame(results_list)
comparison_df.to_csv(os.path.join(OUTPUT_DIR, "comparison_matrix.csv"), index=False)
print("Training complete! Models and evaluation artifacts saved to ml_pipeline/models and ml_pipeline/outputs.")
