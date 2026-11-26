# NBA Game Prediction & Analytics

A machine learning project that predicts NBA game outcomes using historical team performance and statistical features. The project also provides interactive dashboards for exploring team statistics, prediction results and model performance.

## Features

- NBA regular-season data collection (2022–23 to 2026–27).
- Data cleaning and preprocessing.
- Feature engineering using rolling averages from the last 5 and 10 games.
- Game outcome prediction using Logistic Regression, Random Forest and XGBoost.
- Model evaluation using Accuracy, Precision, Recall, F1-score and ROC-AUC.
- Interactive Streamlit dashboard for game predictions and team performance analysis.

## Technologies

- **Programming:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost
- **Visualisation:** Matplotlib, Streamlit
- **Data Source:** NBA API
- **Business Intelligence:** Microsoft Power BI

## Project Structure

```text
nba-game-prediction-analytics/
├── app/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
├── powerbi/
├── reports/
│   └── figures/
├── src/
├── .gitignore
├── README.md
└── requirements.txt
```

## Data Pipeline

1. **Data Collection** – Retrieve NBA regular-season team game logs using the NBA API.
2. **Data Preparation** – Clean and combine home and away team records into game-level data.
3. **Feature Engineering** – Generate rolling performance statistics using the previous 5 and 10 games.
4. **Model Preparation** – Prepare the game-level dataset for machine learning.
5. **Model Training & Evaluation** – Train and compare multiple classification models.
6. **Prediction & Visualisation** – Display predictions and analytical results through interactive dashboards.

## Model Evaluation

Three classification models are evaluated:

- Logistic Regression
- Random Forest
- XGBoost

Evaluation is conducted across two periods:

| Evaluation | Training Seasons | Testing Season |
|---|---|---|
| 1 | 2022–23 to 2024–25 | 2025–26 |
| 2 | 2022–23 to 2025–26 | 2026–27 |

Logistic Regression was selected as the final model based on the average ROC-AUC across both evaluation periods.

## Streamlit Dashboard

The interactive dashboard provides:

- NBA game winner predictions with home and away win probabilities.
- Team performance comparisons using recent game statistics.
- Model evaluation results and performance comparisons.

### Run Locally

```bash
# Clone the repository
git clone https://github.com/ianlim05/nba-game-prediction-analytics.git

# Navigate to the project
cd nba-game-prediction-analytics

# Create a virtual environment
python -m venv .venv

# Activate the virtual environment (Windows)
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the Streamlit dashboard
streamlit run app/streamlit_app.py
```

## Power BI Dashboard

Power BI dashboard files and related resources are available in the `powerbi/` directory.