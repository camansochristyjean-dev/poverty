# Philippine Poverty & Decent Work Analytics Dashboard

An interactive web & mobile-responsive analytics application built with Streamlit, Scikit-Learn, and Plotly based on the Philippine Poverty Dataset (`poverty_dataset_clean.csv`).

## Features
1. **Descriptive Analytics**:
   - Regional Bar Chart (Poor Families by Region)
   - Donut Chart (Share of Poor Families across Top Regions & Geo Levels)
   - Scatter Plot (Poverty Threshold vs. Poor Families with Trendline & Change Indicators)
2. **Predictive Analytics (Poverty Classification)**:
   - Trains **Gaussian Naive Bayes** and **Decision Tree** classifiers to predict `Poverty_Increased` or `High_Poverty_2021`.
   - Interactive feature selection and train/test split controls.
3. **Decent Work Analytics**:
   - Integrates **Logistic Regression** and **Random Forest** alongside Gaussian Naive Bayes and Decision Tree to evaluate Decent Work & Economic Growth (SDG 8 / Threshold & Livelihood vulnerability) indicators.
4. **Comparison Matrix**:
   - Side-by-side evaluation table and grouped bar chart comparing **Accuracy**, **Precision**, **Recall**, and **F1-Score** across all 4 models.
5. **ROC Curve & AUC**:
   - Interactive multi-model ROC curves with calculated Area Under the Curve (AUC) scores.
6. **Confusion Matrix**:
   - Detailed Confusion Matrices for the Poverty models (Gaussian Naive Bayes, Decision Tree) and all four Decent Work models (Gaussian Naive Bayes, Decision Tree, Logistic Regression, Random Forest).

## How to Run Locally
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the Streamlit web/mobile app:
   ```bash
   streamlit run streamlit_app.py
   ```
