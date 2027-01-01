# Loan Eligibility Prediction

A Streamlit dashboard for exploring loan application data, reviewing classification model performance, and generating an educational loan eligibility estimate with a saved Random Forest model.

## Dashboard sections

1. **Classification Review** — application counts, approval rate, and dataset preview.
2. **EDA** — univariate and bivariate charts, correlation heatmap, numerical summaries, and missing-value summary.
3. **Loan Eligibility Prediction** — enter applicant details and view the saved model's estimate.
4. **Classification Model Performance** — compare Logistic Regression, K-Nearest Neighbors, Decision Tree, Random Forest, and Tuned Random Forest using a reproducible stratified test split.
5. **About Project** — project purpose, data preparation, and model notes.

## Project files

- `app.py` — Streamlit dashboard.
- `cleaned_loan_data.csv` — data used by the dashboard and model comparison.
- `random_forest_model.pkl` — saved tuned Random Forest classifier.
- `preprocessor.pkl` — fitted categorical and numeric preprocessing pipeline.
- `requirements.txt` — Python package requirements.
- `classification_predicted_model.py` — original model training and analysis script.

Keep the CSV and both `.pkl` files in the same folder as `app.py`.

## Setup and run

Use Python 3.10 or newer. From the project folder, create and activate a virtual environment if desired, then run:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit will print a local address to open in your browser.

## Notes

- The prediction page uses the saved model and preprocessing artifacts. If either artifact is missing or incompatible with the installed scikit-learn version, prediction will not load.
- The saved artifacts load with scikit-learn 1.6.1; `requirements.txt` pins that version because scikit-learn model files are version-sensitive.
- Model comparison is computed from the project dataset using an 80/20 stratified train/test split with `random_state=42`.
- Predictions are educational estimates based on this dataset, not guarantees or real lending decisions.
