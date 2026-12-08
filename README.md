# Philippine Poverty Descriptive & Predictive Analytics Web App

An interactive Streamlit web application built from the Google Colab poverty dataset (`poverty_dataset_clean.csv` from `camansochristyjean-dev/poverty`), providing:
1. **Descriptive Analytics**: Regional and provincial filtering, KPI metrics, poor family distribution bar charts, 2018 vs. 2021 poverty threshold comparisons, correlation heatmaps, and summary statistics.
2. **Predictive Analytics**: Multi-model training (`Logistic Regression`, `Random Forest`, `Gradient Boosting`, `SVC`, `KNN`) with feature importance plots and an interactive scenario prediction simulator.
3. **Model Comparison Matrix & ROC Curve Matrix**: Side-by-side metric comparison table, grouped performance bar chart, overlay ROC curves, individual ROC curve matrix subplots, and confusion matrix heatmaps.

## Project Structure
```text
├── .streamlit/
│   └── config.toml
├── streamlit_app.py
├── requirements.txt
└── README.md
```

## How to Deploy on Streamlit Community Cloud via GitHub
1. Create a new repository on GitHub (or push these files into `camansochristyjean-dev/poverty`).
2. Upload `streamlit_app.py`, `requirements.txt`, `README.md`, and `.streamlit/config.toml` to the root of your GitHub repository. *(Note: `streamlit_app.py` automatically downloads `poverty_dataset_clean.csv` from GitHub if not present locally, or uses the local CSV if included).*
3. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
4. Click **New app**, select your repository, branch (`main`), and set **Main file path** to `streamlit_app.py`.
5. Click **Deploy!**
