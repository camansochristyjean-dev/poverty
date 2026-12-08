import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

st.set_page_config(
    page_title="Poverty & Decent Work | Predictive Analytics Portal",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Resolve dataset and model paths whether run from repo root or streamlit_dashboard/
CURR_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.abspath(os.path.join(CURR_DIR, ".."))
BASE_DIR = PARENT_DIR if os.path.exists(os.path.join(PARENT_DIR, "data")) else CURR_DIR

DATA_CANDIDATES = [
    os.path.join(CURR_DIR, "data", "Integrated_Survey_on_Labor_and_Employment_Cleaned.csv"),
    os.path.join(PARENT_DIR, "data", "Integrated_Survey_on_Labor_and_Employment_Cleaned.csv"),
    os.path.join(CURR_DIR, "Integrated_Survey_on_Labor_and_Employment_Cleaned.csv"),
]
DATA_PATH = next((p for p in DATA_CANDIDATES if os.path.exists(p)), DATA_CANDIDATES[0])
MODEL_DIR = os.path.join(BASE_DIR, "ml_pipeline", "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "ml_pipeline", "outputs")

EMBEDDED_ISLE_CSV = """Respondent_ID,Age,Sex,City_Municipality,Industry,Occupation,Educational_Attainment,Employment_Status,Monthly_Salary_PHP,Hours_Worked_Per_Week,With_SSS_PhilHealth_PagIBIG,Received_Training
1,29,Male,1,Manufacturing,Machine Operator,High School,Regular,14500,48,Yes,Yes
2,34,Female,2,Retail Trade,Sales Associate,College Graduate,Regular,18000,45,Yes,Yes
3,42,Male,3,Construction,Mason,Elementary,Contractual,11000,54,No,No
4,25,Female,1,IT/BPO,Customer Service Rep,College Graduate,Regular,24000,40,Yes,Yes
5,38,Male,4,Agriculture,Farm Worker,Elementary,Seasonal,8500,50,No,No
6,31,Female,5,Education,Teacher,College Graduate,Regular,27000,40,Yes,Yes
7,45,Male,6,Transportation,Driver,High School,Self-Employed,13000,60,No,No
8,27,Female,2,Healthcare,Nurse,College Graduate,Regular,26000,44,Yes,Yes
9,36,Male,7,Hospitality,Cook,Vocational,Contractual,14000,48,Yes,No
10,50,Female,8,Retail Trade,Store Owner,High School,Self-Employed,16000,56,No,No
11,23,Male,9,IT/BPO,Junior Developer,College Graduate,Regular,32000,40,Yes,Yes
12,41,Female,10,Manufacturing,Assembler,High School,Regular,15500,48,Yes,Yes
13,33,Male,1,Construction,Electrician,Vocational,Contractual,16500,46,Yes,No
14,28,Female,3,Hospitality,Receptionist,College Level,Contractual,12500,48,No,No
15,47,Male,4,Agriculture,Fisherman,Elementary,Self-Employed,9000,55,No,No
16,39,Female,5,Finance,Accountant,College Graduate,Regular,35000,40,Yes,Yes
17,26,Male,6,Retail Trade,Delivery Rider,High School,Contractual,13500,52,No,No
18,35,Female,7,Education,Admin Staff,College Graduate,Regular,19000,40,Yes,Yes
19,44,Male,8,Transportation,Mechanic,Vocational,Regular,17500,48,Yes,No
20,30,Female,9,Healthcare,Midwife,College Graduate,Regular,21000,42,Yes,Yes"""

# Custom SVG Poverty & Decent Work Logo (Mint Green & Warm Gold motif matching Image 1)
POVERTY_LOGO_SVG = """
<svg width="52" height="52" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="mintLeafGrad" x1="10" y1="8" x2="54" y2="56" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#6EE7B7" />
      <stop offset="55%" stop-color="#34D399" />
      <stop offset="100%" stop-color="#FBBF24" />
    </linearGradient>
    <linearGradient id="goldRoofGrad" x1="16" y1="12" x2="48" y2="34" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#FDE68A" />
      <stop offset="100%" stop-color="#F59E0B" />
    </linearGradient>
  </defs>
  <path d="M14 27L32 13L50 27" stroke="url(#goldRoofGrad)" stroke-width="4.2" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="32" cy="24.5" r="3.5" fill="#FDE68A"/>
  <path d="M25.5 34.5C25.5 31.2 28.4 29 32 29C35.6 29 38.5 31.2 38.5 34.5" stroke="#A7F3D0" stroke-width="3.2" stroke-linecap="round"/>
  <path d="M12 37C12 47.5 20.5 54 32 54C26.5 48.5 22 43.5 19.5 36.5C17.2 35.8 14.3 36 12 37Z" fill="url(#mintLeafGrad)"/>
  <path d="M52 37C52 47.5 43.5 54 32 54C37.5 48.5 42 43.5 44.5 36.5C46.8 35.8 49.7 36 52 37Z" fill="url(#mintLeafGrad)"/>
  <path d="M32 39V53" stroke="#ECFDF5" stroke-width="2.6" stroke-linecap="round"/>
</svg>
"""


@st.cache_data
def load_dataset():
    import io
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
    else:
        df = pd.read_csv(io.StringIO(EMBEDDED_ISLE_CSV))
    df["Salary_Num"] = df["Monthly_Salary_PHP"].astype(str).str.replace(",", "").astype(float)
    region_map = {i: f"Region/City {i}" for i in range(1, 11)}
    df["Region_Name"] = df["City_Municipality"].map(region_map).fillna(df["City_Municipality"].astype(str))
    df["Target_Poverty"] = (df["Salary_Num"] < 15000).astype(int)
    df["DW_Fair_Income"] = (df["Salary_Num"] >= 15000).astype(int)
    df["DW_Social_Protection"] = (df["With_SSS_PhilHealth_PagIBIG"] == "Yes").astype(int)
    df["DW_Decent_Hours"] = (df["Hours_Worked_Per_Week"] <= 48).astype(int)
    df["DW_Training"] = (df["Received_Training"] == "Yes").astype(int)
    return df


@st.cache_resource
def get_trained_artifacts(df):
    """Loads saved .joblib models from ml_pipeline/models if present, otherwise trains in-memory seamlessly."""
    feature_cols = [
        "Age",
        "Sex",
        "City_Municipality",
        "Industry",
        "Occupation",
        "Educational_Attainment",
        "Employment_Status",
        "Hours_Worked_Per_Week",
    ]
    targets = {
        "poverty": ("Poverty Prediction", "Target_Poverty"),
        "fair_income": ("DW1: Fair Income", "DW_Fair_Income"),
        "social_protection": ("DW2: Social Protection", "DW_Social_Protection"),
        "decent_hours": ("DW3: Decent Hours", "DW_Decent_Hours"),
        "training": ("DW4: Skill Training", "DW_Training"),
    }

    X_raw = df[feature_cols].copy()
    encoders = {}
    for col in ["Sex", "Industry", "Occupation", "Educational_Attainment", "Employment_Status"]:
        le = LabelEncoder()
        X_raw[col] = le.fit_transform(X_raw[col].astype(str))
        encoders[col] = le

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    models_def = {
        "Gaussian Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42),
    }

    results_list = []
    roc_data = {}
    cm_data = {}
    trained_best = {}

    # Check if saved joblib files already exist on disk
    disk_models_ready = os.path.exists(os.path.join(MODEL_DIR, "scaler.joblib")) and all(
        os.path.exists(os.path.join(MODEL_DIR, f"best_{k}.joblib")) for k in targets
    )
    if disk_models_ready:
        disk_scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
        disk_encoders = joblib.load(os.path.join(MODEL_DIR, "encoders.joblib"))
    else:
        disk_scaler = scaler
        disk_encoders = encoders

    for key, (target_label, target_col) in targets.items():
        y = df[target_col]
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.25, random_state=42, stratify=y
        )

        best_f1 = -1.0
        best_model = None
        best_cm = None
        best_model_name = ""
        roc_data[target_label] = {}

        for model_name, model in models_def.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]

            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_auc = auc(fpr, tpr)

            results_list.append(
                {
                    "Target Domain": target_label,
                    "Algorithm": model_name,
                    "Accuracy": round(acc, 4),
                    "Precision": round(prec, 4),
                    "Recall": round(rec, 4),
                    "F1-Score": round(f1, 4),
                    "ROC-AUC": round(roc_auc, 4),
                }
            )
            roc_data[target_label][model_name] = {"fpr": fpr, "tpr": tpr, "auc": roc_auc}

            if f1 >= best_f1:
                best_f1 = f1
                best_model = model
                best_cm = confusion_matrix(y_test, y_pred)
                best_model_name = model_name

        if disk_models_ready:
            trained_best[key] = joblib.load(os.path.join(MODEL_DIR, f"best_{key}.joblib"))
        else:
            trained_best[key] = best_model

        cm_data[target_label] = {"matrix": best_cm, "algorithm": best_model_name}

    matrix_path = os.path.join(OUTPUT_DIR, "comparison_matrix.csv")
    if os.path.exists(matrix_path):
        comparison_df = pd.read_csv(matrix_path)
    else:
        comparison_df = pd.DataFrame(results_list)

    return disk_scaler, disk_encoders, trained_best, comparison_df, roc_data, cm_data


# --- SIDEBAR (Image 1 Mint Green Layout + Image 2 Navigation Items) ---
with st.sidebar:
    st.markdown(
        f"""
        <div style="padding: 4px 2px 6px 2px;">
            <div style="margin-bottom: 10px;">{POVERTY_LOGO_SVG}</div>
            <div style="font-size: 24px; font-weight: 800; color: #FFFFFF; line-height: 1.2; letter-spacing: -0.02em;">
                Poverty &amp; Decent Work
            </div>
            <div style="font-size: 13px; color: #A7F3D0; margin-top: 4px; font-weight: 500;">
                Predictive Analytics Portal
            </div>
        </div>
        <hr style="border: none; border-top: 1px solid rgba(167, 243, 208, 0.22); margin: 16px 0;" />
        """,
        unsafe_allow_html=True,
    )

    dark_mode = st.toggle("Dark mode", value=False)

    st.markdown(
        """
        <div style="font-size: 11px; font-weight: 700; letter-spacing: 0.14em; text-transform: uppercase; color: #86EFAC; margin: 18px 0 8px 2px;">
            NAVIGATION
        </div>
        """,
        unsafe_allow_html=True,
    )

    nav_choice = st.radio(
        "Navigation",
        [
            "1. Descriptive Analytics",
            "2. Predictive & Decent Work Models",
            "3. Comparison Matrix",
            "4. ROC Curve & AUC",
            "5. Confusion Matrices",
        ],
        label_visibility="collapsed",
    )

    st.markdown(
        """
        <div style="margin-top: 28px; padding: 12px 14px; border-radius: 12px; background: rgba(255,255,255,0.08); border: 1px solid rgba(167,243,208,0.2);">
            <div style="font-size: 12px; font-weight: 700; color: #ECFDF5;">● ISLE Dataset Active</div>
            <div style="font-size: 11px; color: #A7F3D0; margin-top: 2px;">Integrated Survey on Labor &amp; Employment</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --- MINT GREEN THEME CSS (Matches Image 1 Aesthetic in Light & Dark Mode) ---
if dark_mode:
    app_bg = "#071B15"
    card_bg = "#0D2B22"
    card_border = "#1F5243"
    text_primary = "#ECFDF5"
    text_secondary = "#99D5C3"
    plotly_template = "plotly_dark"
else:
    app_bg = "#F1FAF6"
    card_bg = "#FFFFFF"
    card_border = "#CBECE0"
    text_primary = "#0B3328"
    text_secondary = "#3E6B5D"
    plotly_template = "plotly_white"

st.markdown(
    f"""
    <style>
    /* Main Workspace Background */
    .stApp {{
        background-color: {app_bg};
        color: {text_primary};
    }}

    /* Mint Green Sidebar matching Image 1 */
    section[data-testid="stSidebar"] {{
        background-color: #0D4A3A !important;
        border-right: 1px solid rgba(167, 243, 208, 0.18);
    }}
    section[data-testid="stSidebar"] * {{
        color: #ECFDF5;
    }}

    /* Style Streamlit Radio Options as Rounded Pill Cards (Image 1 Active Pill Style) */
    section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
        background: transparent;
        border: 1.5px solid transparent;
        border-radius: 14px;
        padding: 10px 14px !important;
        margin-bottom: 6px !important;
        transition: all 0.18s ease;
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{
        background: rgba(167, 243, 208, 0.12);
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
        background: rgba(167, 243, 208, 0.22) !important;
        border: 1.5px solid rgba(167, 243, 208, 0.55) !important;
        border-left: 4px solid #A7F3D0 !important;
        font-weight: 700 !important;
    }}

    /* Hero Banner matching Image 1's Rounded Right-Hand Card */
    .mint-hero-banner {{
        background: linear-gradient(135deg, #0D5C47 0%, #178265 55%, #34B88E 100%);
        border-radius: 20px;
        padding: 28px 32px;
        color: #FFFFFF;
        margin-bottom: 24px;
        box-shadow: 0 12px 28px rgba(13, 92, 71, 0.16);
        position: relative;
        overflow: hidden;
    }}
    .mint-kpi-card {{
        background-color: {card_bg};
        border: 1px solid {card_border};
        border-radius: 16px;
        padding: 18px 20px;
        box-shadow: 0 4px 14px rgba(13, 74, 58, 0.05);
    }}
    .mint-section-card {{
        background-color: {card_bg};
        border: 1px solid {card_border};
        border-radius: 18px;
        padding: 22px;
        margin-bottom: 20px;
    }}
    div.stButton > button[kind="primary"], div[data-testid="stFormSubmitButton"] button {{
        background: linear-gradient(135deg, #0D5C47 0%, #10B981 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        padding: 0.65rem 1.2rem !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# Load Data & Models
df = load_dataset()
scaler, encoders, best_models, comparison_df, roc_data, cm_data = get_trained_artifacts(df)

# Top Mint Hero Header
st.markdown(
    """
    <div class="mint-hero-banner">
        <div style="display: inline-block; padding: 4px 12px; border-radius: 999px; background: rgba(255,255,255,0.18); font-size: 11px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 10px;">
            ISLE Socio-Economic &amp; Labor Intelligence
        </div>
        <div style="font-size: 28px; font-weight: 800; letter-spacing: -0.02em; margin-bottom: 6px;">
            Poverty &amp; Decent Work Analytics Dashboard
        </div>
        <div style="font-size: 14.5px; color: #D1FAE5; max-width: 720px; line-height: 1.5;">
            Machine learning analytics across Poverty Incidence and the 4 Decent Work Pillars (Fair Income, Social Protection, Decent Hours, and Skill Training).
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# 1. DESCRIPTIVE ANALYTICS
# ==============================================================================
if nav_choice == "1. Descriptive Analytics":
    total_records = len(df)
    avg_salary = df["Salary_Num"].mean()
    poverty_rate = df["Target_Poverty"].mean() * 100
    social_prot_rate = df["DW_Social_Protection"].mean() * 100

    c1, c2, c3, c4 = st.columns(4)
    kpis = [
        (c1, "Total ISLE Respondents", f"{total_records}", "Cleaned survey records"),
        (c2, "Average Monthly Salary", f"₱{avg_salary:,.0f}", "Across 10 cities/regions"),
        (c3, "Poverty Incidence (<₱15k)", f"{poverty_rate:.1f}%", "Below decent income threshold"),
        (c4, "Social Protection Rate", f"{social_prot_rate:.1f}%", "With SSS, PhilHealth & Pag-IBIG"),
    ]
    for col, label, val, sub in kpis:
        with col:
            st.markdown(
                f"""
                <div class="mint-kpi-card">
                    <div style="font-size: 12.5px; font-weight: 600; color: {text_secondary};">{label}</div>
                    <div style="font-size: 26px; font-weight: 800; color: {text_primary}; margin: 6px 0 4px 0;">{val}</div>
                    <div style="font-size: 12px; color: {text_secondary};">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns(2)
    with col_left:
        reg_df = (
            df.groupby("Region_Name", as_index=False)["Salary_Num"]
            .mean()
            .sort_values("Salary_Num", ascending=True)
        )
        fig_bar = px.bar(
            reg_df,
            x="Salary_Num",
            y="Region_Name",
            orientation="h",
            title="Average Monthly Salary (PHP) by Region/City",
            labels={"Salary_Num": "Average Salary (PHP)", "Region_Name": "City / Municipality"},
            color_discrete_sequence=["#10B981"],
            template=plotly_template,
        )
        fig_bar.update_layout(margin=dict(l=10, r=10, t=45, b=10), height=370)
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_right:
        emp_df = df["Employment_Status"].value_counts().reset_index()
        emp_df.columns = ["Employment_Status", "Count"]
        fig_donut = px.pie(
            emp_df,
            names="Employment_Status",
            values="Count",
            hole=0.55,
            title="Employment Status Breakdown",
            color_discrete_sequence=["#10B981", "#34D399", "#059669", "#F59E0B"],
            template=plotly_template,
        )
        fig_donut.update_layout(margin=dict(l=10, r=10, t=45, b=10), height=370)
        st.plotly_chart(fig_donut, use_container_width=True)

    fig_scatter = px.scatter(
        df,
        x="Hours_Worked_Per_Week",
        y="Salary_Num",
        color="Sex",
        symbol="With_SSS_PhilHealth_PagIBIG",
        hover_data=["Industry", "Occupation", "Employment_Status"],
        title="Monthly Salary vs. Weekly Hours Worked",
        labels={
            "Hours_Worked_Per_Week": "Hours Worked Per Week",
            "Salary_Num": "Monthly Salary (PHP)",
            "With_SSS_PhilHealth_PagIBIG": "Social Protection",
        },
        color_discrete_map={"Male": "#059669", "Female": "#F59E0B"},
        template=plotly_template,
    )
    fig_scatter.update_traces(marker=dict(size=12, opacity=0.88))
    fig_scatter.update_layout(margin=dict(l=10, r=10, t=45, b=10), height=380)
    st.plotly_chart(fig_scatter, use_container_width=True)

    with st.expander("View Cleaned ISLE Survey Dataset"):
        st.dataframe(df.drop(columns=["Salary_Num", "Region_Name"]), use_container_width=True)

# ==============================================================================
# 2. PREDICTIVE & DECENT WORK MODELS
# ==============================================================================
elif nav_choice == "2. Predictive & Decent Work Models":
    st.subheader("Worker Poverty & 4 Decent Work Pillars Predictor")
    st.caption("Evaluate Poverty incidence and Decent Work compliance using the trained classification models.")

    with st.form("worker_predictor_form"):
        r1c1, r1c2, r1c3, r1c4 = st.columns(4)
        age = r1c1.number_input("Age", min_value=15, max_value=80, value=30)
        sex = r1c2.selectbox("Sex", ["Male", "Female"])
        city = r1c3.number_input("City / Municipality (1–10)", min_value=1, max_value=10, value=1)
        hours = r1c4.number_input("Hours Worked / Week", min_value=10, max_value=90, value=48)

        r2c1, r2c2, r2c3, r2c4 = st.columns(4)
        industries = sorted(df["Industry"].unique().tolist())
        educations = sorted(df["Educational_Attainment"].unique().tolist())
        statuses = sorted(df["Employment_Status"].unique().tolist())

        industry = r2c1.selectbox("Industry", industries, index=industries.index("Manufacturing") if "Manufacturing" in industries else 0)
        occupation = r2c2.text_input("Occupation", value="Machine Operator")
        education = r2c3.selectbox("Educational Attainment", educations, index=educations.index("High School") if "High School" in educations else 0)
        emp_status = r2c4.selectbox("Employment Status", statuses, index=statuses.index("Regular") if "Regular" in statuses else 0)

        submitted = st.form_submit_button("Run Poverty & 4 Decent Work Models", use_container_width=True)

    if submitted:
        def safe_encode(col_name, val):
            le = encoders[col_name]
            return int(le.transform([val])[0]) if val in le.classes_ else 0

        features = np.array(
            [[
                age,
                safe_encode("Sex", sex),
                city,
                safe_encode("Industry", industry),
                safe_encode("Occupation", occupation),
                safe_encode("Educational_Attainment", education),
                safe_encode("Employment_Status", emp_status),
                hours,
            ]]
        )
        scaled = scaler.transform(features)

        card_specs = [
            ("poverty", "Poverty Risk", True),
            ("fair_income", "DW1: Fair Income", False),
            ("social_protection", "DW2: Social Protection", False),
            ("decent_hours", "DW3: Decent Hours", False),
            ("training", "DW4: Skill Training", False),
        ]

        cols = st.columns(5)
        for col, (key, label, is_poverty) in zip(cols, card_specs):
            model = best_models[key]
            pred = int(model.predict(scaled)[0])
            prob = float(model.predict_proba(scaled)[0][1])
            favorable = (pred == 0) if is_poverty else (pred == 1)
            accent = "#059669" if favorable else "#D97706"
            status_txt = (
                ("AT RISK (1)" if pred == 1 else "ABOVE LINE (0)")
                if is_poverty
                else ("ATTAINED (1)" if pred == 1 else "DEFICIT (0)")
            )
            with col:
                st.markdown(
                    f"""
                    <div class="mint-kpi-card" style="border: 1.5px solid {accent};">
                        <div style="font-size: 11.5px; font-weight: 800; text-transform: uppercase; color: {text_secondary};">{label}</div>
                        <div style="font-size: 20px; font-weight: 800; color: {accent}; margin: 8px 0 4px 0;">{status_txt}</div>
                        <div style="font-size: 12px; color: {text_secondary};">Confidence: <strong>{prob * 100:.1f}%</strong></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

# ==============================================================================
# 3. COMPARISON MATRIX
# ==============================================================================
elif nav_choice == "3. Comparison Matrix":
    st.subheader("Predictive Model Comparison Matrix")
    domains = ["All"] + comparison_df["Target Domain"].unique().tolist()
    selected_domain = st.selectbox("Filter by Target Domain", domains)

    view_df = comparison_df if selected_domain == "All" else comparison_df[comparison_df["Target Domain"] == selected_domain]
    st.dataframe(
        view_df.style.format(
            {
                "Accuracy": "{:.2%}",
                "Precision": "{:.2%}",
                "Recall": "{:.2%}",
                "F1-Score": "{:.2%}",
                "ROC-AUC": "{:.4f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

# ==============================================================================
# 4. ROC CURVE & AUC
# ==============================================================================
elif nav_choice == "4. ROC Curve & AUC":
    st.subheader("ROC Curve & Area Under Curve (AUC)")
    target_choices = list(roc_data.keys())
    selected_roc_target = st.selectbox("Select Target Domain", target_choices)

    fig_roc = go.Figure()
    palette = {
        "Random Forest": "#059669",
        "Logistic Regression": "#10B981",
        "Gaussian Naive Bayes": "#F59E0B",
        "Decision Tree": "#3B82F6",
    }
    for algo_name, vals in roc_data[selected_roc_target].items():
        fig_roc.add_trace(
            go.Scatter(
                x=vals["fpr"],
                y=vals["tpr"],
                mode="lines+markers",
                name=f"{algo_name} (AUC = {vals['auc']:.2f})",
                line=dict(width=3, color=palette.get(algo_name, "#10B981")),
            )
        )
    fig_roc.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Guess (AUC = 0.50)",
            line=dict(dash="dash", color="#94A3B8", width=1.5),
        )
    )
    fig_roc.update_layout(
        title=f"Receiver Operating Characteristic — {selected_roc_target}",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        template=plotly_template,
        height=450,
    )
    st.plotly_chart(fig_roc, use_container_width=True)

# ==============================================================================
# 5. CONFUSION MATRICES
# ==============================================================================
elif nav_choice == "5. Confusion Matrices":
    st.subheader("Best Model Confusion Matrices")
    st.caption("Hold-out test set evaluation across Poverty Prediction and the 4 Decent Work Pillars.")

    items = list(cm_data.items())
    row1 = st.columns(3)
    row2 = st.columns(2)
    grid_cols = row1 + row2

    for col, (target_label, info) in zip(grid_cols, items):
        cm = info["matrix"]
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Pred 0", "Pred 1"],
            y=["Actual 0", "Actual 1"],
            color_continuous_scale=["#ECFDF5", "#34D399", "#065F46"],
            title=f"{target_label}<br><sup>Best: {info['algorithm']}</sup>",
            template=plotly_template,
        )
        fig_cm.update_layout(coloraxis_showscale=False, height=300, margin=dict(l=10, r=10, t=55, b=10))
        with col:
            st.plotly_chart(fig_cm, use_container_width=True)
