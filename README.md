# 🏠 House Price Prediction – Machine Learning Project

## Project Overview
An end-to-end Machine Learning application that predicts residential property prices using an optimized Extra Trees Regression model. The application allows users to enter property characteristics, estimate house prices, compare alternative property configurations, and explore model interpretability.

## Business Objective
To develop a predictive solution that estimates residential property values based on important property characteristics, helping users understand the factors influencing house prices.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Extra Trees Regressor
- Streamlit
- Matplotlib / Seaborn
- Joblib

## Machine Learning Workflow
1. Data loading and preprocessing
2. Exploratory Data Analysis (EDA)
3. Feature engineering
4. Categorical and numerical feature processing
5. Model training and hyperparameter tuning
6. Cross-validation and model evaluation
7. Feature importance analysis
8. Model serialization using Joblib
9. Interactive application development using Streamlit

## Model Performance

| Evaluation Metric | Result |
|---|---:|
| MAE | $16,847.43 |
| RMSE | $27,064.11 |
| R² Score | 0.9045 |
| Cross-validation RMSE | $28,979.25 |

**Final Model:** Tuned Extra Trees Regressor

## Application Features
- Interactive house price prediction
- 91 property input features
- Property A vs Property B price comparison
- Feature importance visualization
- Prediction error analysis
- Downloadable prediction report

## Project Structure

```text
PRCP-1020/
│
├── models/
│   ├── extra_trees_model.pkl
│   ├── feature_metadata.pkl
│   └── input_defaults.pkl
│
├── House_Price_Prediction.ipynb
├── app.py
├── data.csv
├── requirements.txt
├── README.md
└── .gitignore
```

## Run Locally

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd PRCP-1020
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch the application:

```bash
streamlit run app.py
```

## Model Interpretability

The application includes feature importance analysis to identify the property characteristics contributing most to model predictions.

## Disclaimer
Predictions are machine learning estimates and should not be considered guaranteed property market valuations.

## Author
**Antony Bevin**

Aspiring AI/ML Engineer | Data Science | Machine Learning | Python

