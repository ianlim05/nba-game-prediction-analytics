# NBA Game Prediction & Analytics

A machine learning project that predicts NBA game outcomes using historical team performance and statistical features. The project also provides interactive dashboards for exploring team statistics, prediction results and model performance.

## Features

- NBA regular-season data collection (2022–23 to 2026–27).
- Data cleaning and preprocessing.
- Feature engineering using rolling averages from the last 5 and 10 games.
- Game outcome prediction using Logistic Regression, Random Forest and XGBoost.
- Model evaluation using Accuracy, Precision, Recall, F1-score and ROC-AUC.
- Interactive Streamlit dashboard for game predictions and team performance analysis.
- Power BI dashboards for NBA overview, team performance and model evaluation.

## Technologies

- **Programming:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost
- **Data Visualisation:** Matplotlib
- **Dashboard Development:** Streamlit, Microsoft Power BI
- **Data Source:** NBA API

## Project Structure

```text
nba-game-prediction-analytics/
├── app/
├── data/
│   ├── raw/
│   └── processed/
├── models/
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

### Average Model Performance

| Model | Accuracy | F1-score | ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression | 65.44% | 70.28% | 71.29% |
| Random Forest | 64.99% | 70.82% | 71.19% |
| XGBoost | 64.48% | 69.53% | 69.30% |

Logistic Regression was selected as the final model because it achieved the highest average ROC-AUC (71.29%) across both evaluation periods.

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

The Power BI report includes three interactive pages:

- **NBA Overview:** Game statistics, home and away wins, and scoring trends.
- **Team Performance:** Team wins, losses, win percentage, scoring, rebounds and assists.
- **Model Evaluation:** Model performance comparison and evaluation across testing seasons.

Power BI report: `powerbi/NBA_Analytics_Dashboard.pbix`

## Dashboard Preview

### Streamlit Application

![Streamlit Dashboard](reports/figures/streamlit_dashboard.png)

### Power BI Dashboard

![NBA Overview](reports/figures/nba_overview.png)

![Team Performance](reports/figures/team_performance.png)

![Model Evaluation](reports/figures/model_evaluation.png)