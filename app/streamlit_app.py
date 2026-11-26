import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import subprocess
import sys

from datetime import datetime
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT_DIR / "models" / "best_nba_model.pkl"
FEATURE_PATH = ROOT_DIR / "models" / "feature_columns.pkl"
DATA_PATH = ROOT_DIR / "data" / "processed" / "nba_team_features.csv"
REPORT_PATH = ROOT_DIR / "reports" / "model_evaluation_results.csv"
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "nba_game_logs.csv"


# --------------------------------------------------
# 2. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="NBA Game Analytics",
    page_icon="🏀",
    layout="wide"
)


# --------------------------------------------------
# 3. CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
    .stApp {
        background-color: #101827;
    }

    [data-testid="stHeader"] {
        background-color: #101827;
    }

    .main-title {
        font-size: 34px;
        font-weight: 800;
        color: #FFFFFF;
        letter-spacing: -0.8px;
        margin-bottom: 2px;
    }

    .subtitle {
        font-size: 15px;
        color: #9CA3AF;
        margin-bottom: 24px;
    }

    .section-heading {
        font-size: 21px;
        font-weight: 700;
        color: #F3F4F6;
        margin-top: 8px;
        margin-bottom: 14px;
    }

    .team-label {
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 1px;
        margin-bottom: 5px;
    }

    .home-label {
        color: #38BDF8;
    }

    .away-label {
        color: #F87171;
    }

    .winner-card {
        background-color: #17243A;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 22px;
        text-align: center;
        margin-top: 12px;
    }

    .winner-caption {
        font-size: 12px;
        color: #9CA3AF;
        font-weight: 700;
        letter-spacing: 1px;
    }

    .winner-name {
        font-size: 28px;
        font-weight: 800;
        color: #4ADE80;
        margin-top: 8px;
    }

    .stButton > button {
        width: 100%;
        height: 46px;
        border-radius: 8px;
        font-weight: 700;
    }

    [data-testid="stMetric"] {
        background-color: #17243A;
        border: 1px solid #29384F;
        border-radius: 10px;
        padding: 16px 18px;
    }

    [data-testid="stMetricLabel"] {
        color: #AAB6C8;
        font-size: 13px;
    }

    [data-testid="stMetricValue"] {
        color: #FFFFFF;
        font-size: 29px;
        font-weight: 750;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #29384F;
        border-radius: 10px;
    }

    hr {
        border-color: #29384F;
    }

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 4. DATA REFRESH FUNCTION
# --------------------------------------------------

def refresh_nba_data():

    scripts = [
        ROOT_DIR / "src" / "data_collection.py",
        ROOT_DIR / "src" / "data_preparation.py",
        ROOT_DIR / "src" / "feature_engineering.py",
        ROOT_DIR / "src" / "model_preparation.py"
    ]

    for script in scripts:

        if not script.exists():
            st.error(f"Script not found: {script}")
            return False

    try:
        with st.spinner("Updating NBA data and processing datasets..."):

            for script in scripts:

                result = subprocess.run(
                    [sys.executable, str(script)],
                    cwd=ROOT_DIR,
                    capture_output=True,
                    text=True,
                    timeout=600
                )

                if result.returncode != 0:
                    st.error(
                        f"Failed to execute {script.name}."
                    )

                    if result.stderr:
                        st.code(result.stderr)

                    return False

        st.cache_data.clear()
        st.cache_resource.clear()
        st.session_state.pop("prediction", None)

        return True

    except subprocess.TimeoutExpired:
        st.error(
            "Data refresh timed out. Please try again."
        )
        return False

    except Exception as error:
        st.error(f"Data refresh failed: {error}")
        return False

# --------------------------------------------------
# 5. LOAD SAVED RESOURCES
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_features():
    return joblib.load(FEATURE_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_evaluation_results():
    return pd.read_csv(REPORT_PATH)


try:
    model = load_model()
    feature_columns = load_features()
    team_data = load_data()

except FileNotFoundError as error:
    st.error(f"Required project file not found: {error}")
    st.stop()

except Exception as error:
    st.error(f"Error loading project files: {error}")
    st.stop()


# --------------------------------------------------
# 6. PREPARE LATEST TEAM STATISTICS
# --------------------------------------------------

team_data["GAME_DATE"] = pd.to_datetime(
    team_data["GAME_DATE"]
)

team_data = team_data.sort_values(
    ["GAME_DATE", "GAME_ID"]
)

latest_stats = (
    team_data.groupby("TEAM_ABBREVIATION")
    .tail(1)
    .set_index("TEAM_ABBREVIATION")
    .copy()
)

# Recalculate rolling statistics for the next game.
# Include each team's latest completed game.

rolling_features = [
    "PTS",
    "REB",
    "AST",
    "TOV",
    "FG_PCT",
    "FG3_PCT",
    "FT_PCT",
    "PLUS_MINUS",
    "WIN"
]

for team in latest_stats.index:

    team_games = team_data[
        team_data["TEAM_ABBREVIATION"] == team
    ].sort_values(["GAME_DATE", "GAME_ID"])

    for window in [5, 10]:

        recent_games = team_games.tail(window)

        for feature in rolling_features:

            rolling_column = f"LAST_{window}_{feature}"

            latest_stats.loc[team, rolling_column] = (
                recent_games[feature].mean()
            )

    # Future game rest days are unknown.
    # Allow the model's existing imputer to handle this value.
    latest_stats.loc[team, "REST_DAYS"] = float("nan")


teams = sorted(latest_stats.index.tolist())

if len(teams) < 2:
    st.error("Not enough teams available in the dataset.")
    st.stop()


# --------------------------------------------------
# 7. DASHBOARD HEADER
# --------------------------------------------------

header_col, update_col, date_col = st.columns([6, 1.5, 2])

with header_col:
    st.markdown(
        '<div class="main-title">🏀 NBA GAME ANALYTICS</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Game prediction and historical team performance'
        '</div>',
        unsafe_allow_html=True
    )

with update_col:
    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

    if st.button(
        "↻ Refresh",
        type="secondary",
        width="stretch",
        help="Fetch the latest NBA data and update datasets"
    ):
        success = refresh_nba_data()

        if success:
            st.success("NBA data updated successfully!")
            st.rerun()

with date_col:
    st.markdown("<div style='height: 25px;'></div>", unsafe_allow_html=True)

    if RAW_DATA_PATH.exists():
        last_updated = datetime.fromtimestamp(
            RAW_DATA_PATH.stat().st_mtime
        )

        st.caption(
            f"Last Updated\n"
            f"{last_updated.strftime('%d %b %Y, %I:%M %p')}"
        )

st.info(
    "Predictions use historical NBA team statistics from "
    "the 2022–23 to 2026–27 seasons. "
    "Live NBA data is not included."
)


# --------------------------------------------------
# 8. TEAM SELECTION
# --------------------------------------------------

st.markdown(
    '<div class="section-heading">Game Prediction</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns([5, 1, 5])

with col1:
    st.markdown(
        '<div class="team-label home-label">HOME TEAM</div>',
        unsafe_allow_html=True
    )

    home_team = st.selectbox(
        "Select Home Team",
        teams,
        index=teams.index("BOS") if "BOS" in teams else 0
    )

with col2:
    st.markdown(
        "<div style='text-align:center; padding-top:32px; "
        "font-size:22px; font-weight:800; color:#94A3B8;'>VS</div>",
        unsafe_allow_html=True
    )

with col3:
    st.markdown(
        '<div class="team-label away-label">AWAY TEAM</div>',
        unsafe_allow_html=True
    )

    away_options = [team for team in teams if team != home_team]

    away_team = st.selectbox(
        "Select Away Team",
        away_options
    )


# --------------------------------------------------
# 9. GAME PREDICTION
# --------------------------------------------------

if st.button("Predict Game Outcome", type="primary"):

    home_stats = latest_stats.loc[home_team]
    away_stats = latest_stats.loc[away_team]

    input_data = {}

    for feature in feature_columns:

        if feature.startswith("HOME_"):
            original_feature = feature.replace("HOME_", "", 1)
            input_data[feature] = home_stats[original_feature]

        elif feature.startswith("AWAY_"):
            original_feature = feature.replace("AWAY_", "", 1)
            input_data[feature] = away_stats[original_feature]

    input_df = pd.DataFrame(
        [input_data],
        columns=feature_columns
    )

    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]

    home_probability = probabilities[1] * 100
    away_probability = probabilities[0] * 100

    predicted_winner = (
        home_team if prediction == 1 else away_team
    )

    st.session_state["prediction"] = {
        "home_team": home_team,
        "away_team": away_team,
        "home_probability": home_probability,
        "away_probability": away_probability,
        "predicted_winner": predicted_winner
    }


# --------------------------------------------------
# 10. DISPLAY PREDICTION RESULT
# --------------------------------------------------

if "prediction" in st.session_state:

    result = st.session_state["prediction"]

    if (
        result["home_team"] != home_team
        or result["away_team"] != away_team
    ):
        del st.session_state["prediction"]
        st.rerun()

    st.divider()

    st.markdown(
        '<div class="section-heading">Prediction Result</div>',
        unsafe_allow_html=True
    )

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        st.metric(
            f"{home_team} · Home Win Probability",
            f"{result['home_probability']:.2f}%"
        )
        st.progress(result["home_probability"] / 100)

    with result_col2:
        st.metric(
            f"{away_team} · Away Win Probability",
            f"{result['away_probability']:.2f}%"
        )
        st.progress(result["away_probability"] / 100)

    st.markdown(
        f"""
        <div class="winner-card">
            <div class="winner-caption">MODEL-PREDICTED WINNER</div>
            <div class="winner-name">
                🏆 {result['predicted_winner']}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.caption(
        "Probabilities are experimental model estimates, "
        "not guarantees of actual game outcomes."
    )


# --------------------------------------------------
# 11. HISTORICAL TEAM COMPARISON
# --------------------------------------------------

st.divider()

st.markdown(
    '<div class="section-heading">Historical Team Comparison</div>',
    unsafe_allow_html=True
)

home_stats = latest_stats.loc[home_team]
away_stats = latest_stats.loc[away_team]

date_col1, date_col2 = st.columns(2)

with date_col1:
    st.caption(
        f"{home_team} · Latest game: "
        f"{home_stats['GAME_DATE'].date()}"
    )

with date_col2:
    st.caption(
        f"{away_team} · Latest game: "
        f"{away_stats['GAME_DATE'].date()}"
    )


# Comparison metric cards
comparison_metrics = [
    ("Average Points · Last 5 Games", "LAST_5_PTS", "number"),
    ("Average Points · Last 10 Games", "LAST_10_PTS", "number"),
    ("Average Rebounds · Last 5 Games", "LAST_5_REB", "number"),
    ("Average Assists · Last 5 Games", "LAST_5_AST", "number"),
    ("Win Rate · Last 5 Games", "LAST_5_WIN", "percent"),
    ("Win Rate · Last 10 Games", "LAST_10_WIN", "percent")
]

for i in range(0, len(comparison_metrics), 2):

    metric_col1, metric_col2 = st.columns(2)

    for col, metric in zip(
        [metric_col1, metric_col2],
        comparison_metrics[i:i + 2]
    ):

        metric_name, feature_name, value_type = metric

        home_value = home_stats[feature_name]
        away_value = away_stats[feature_name]

        if value_type == "percent":
            home_display = f"{home_value:.1%}"
            away_display = f"{away_value:.1%}"
        else:
            home_display = f"{home_value:.2f}"
            away_display = f"{away_value:.2f}"

        with col:
            st.markdown(f"**{metric_name}**")

            team_col1, team_col2 = st.columns(2)

            with team_col1:
                st.metric(
                    home_team,
                    home_display
                )

            with team_col2:
                st.metric(
                    away_team,
                    away_display
                )


# --------------------------------------------------
# 12. TEAM PERFORMANCE CHART
# --------------------------------------------------

st.markdown("---")
st.subheader("Team Performance")
st.caption("Compare recent performance between the selected teams.")

# Select performance period
period = st.selectbox(
    "Performance Period",
    options=["Last 5 Games", "Last 10 Games"],
    index=0
)

# Select corresponding features
if period == "Last 5 Games":
    points_col = "LAST_5_PTS"
    rebounds_col = "LAST_5_REB"
    assists_col = "LAST_5_AST"
else:
    points_col = "LAST_10_PTS"
    rebounds_col = "LAST_10_REB"
    assists_col = "LAST_10_AST"

# Prepare comparison data
performance_data = pd.DataFrame({
    "Team": [home_team, away_team],
    "Average Points": [
        float(home_stats[points_col]),
        float(away_stats[points_col])
    ],
    "Average Rebounds": [
        float(home_stats[rebounds_col]),
        float(away_stats[rebounds_col])
    ],
    "Average Assists": [
        float(home_stats[assists_col]),
        float(away_stats[assists_col])
    ]
})

# Display actual statistics
st.markdown("#### Performance Summary")

display_data = performance_data.copy()

for column in ["Average Points", "Average Rebounds", "Average Assists"]:
    display_data[column] = display_data[column].round(1)

st.dataframe(
    display_data,
    hide_index=True,
    width="stretch"
)

# Draw separate horizontal bar charts
st.markdown("#### Statistical Comparison")

metrics = [
    ("Average Points", "Points Per Game"),
    ("Average Rebounds", "Rebounds Per Game"),
    ("Average Assists", "Assists Per Game")
]

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

team_colors = ["#3B82F6", "#F59E0B"]

for ax, (column, title) in zip(axes, metrics):

    values = performance_data[column].tolist()
    teams_list = performance_data["Team"].tolist()

    bars = ax.barh(
        teams_list,
        values,
        color=team_colors,
        height=0.5
    )

    ax.set_title(title, fontsize=11, fontweight="bold", pad=12)
    ax.set_xlabel("Average")
    ax.set_xlim(0, max(values) * 1.25)

    ax.grid(axis="x", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)

    # Display numerical values beside each bar
    for bar, value in zip(bars, values):
        ax.text(
            value + max(values) * 0.025,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}",
            va="center",
            fontsize=10,
            fontweight="bold"
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.invert_yaxis()

plt.tight_layout()

st.pyplot(fig, width="stretch")

plt.close(fig)


# --------------------------------------------------
# 13. MODEL EVALUATION
# --------------------------------------------------

st.divider()

st.markdown(
    '<div class="section-heading">Model Evaluation</div>',
    unsafe_allow_html=True
)

st.caption(
    "Historical validation and current-season evaluation of the three trained models."
)

try:
    evaluation_data = load_evaluation_results()

    required_columns = [
        "Evaluation",
        "Training Seasons",
        "Testing Season",
        "Model",
        "Training Records",
        "Testing Records",
        "Baseline Accuracy",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in evaluation_data.columns
    ]

    if missing_columns:
        st.error(
            "The evaluation report is missing these columns: "
            + ", ".join(missing_columns)
        )
    else:
        evaluation_options = {
            "Evaluation 1 · Historical Validation (2025–26)": "Evaluation 1",
            "Evaluation 2 · Current Season (2026–27)": "Evaluation 2"
        }

        selected_evaluation_label = st.selectbox(
            "Select Evaluation",
            list(evaluation_options.keys())
        )

        selected_evaluation = evaluation_options[selected_evaluation_label]

        selected_results = evaluation_data[
            evaluation_data["Evaluation"] == selected_evaluation
        ].copy()

        if selected_results.empty:
            st.warning(
                f"No results found for {selected_evaluation}. "
                "Check reports/model_evaluation_results.csv."
            )
        else:
            selected_results = selected_results.sort_values("Model")

            first_result = selected_results.iloc[0]

            info_col1, info_col2, info_col3 = st.columns(3)

            info_col1.metric(
                "Training Records",
                f"{int(first_result['Training Records']):,}"
            )
            info_col2.metric(
                "Testing Records",
                f"{int(first_result['Testing Records']):,}"
            )
            info_col3.metric(
                "Home-Win Baseline",
                f"{first_result['Baseline Accuracy']:.2%}"
            )

            st.markdown("#### Model Performance Results")

            display_results = selected_results[
                ["Model", "Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
            ].copy()

            for column in ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]:
                display_results[column] = display_results[column].map(
                    lambda value: f"{value:.2%}"
                )

            st.dataframe(
                display_results,
                hide_index=True,
                width="stretch"
            )

            st.markdown("#### Accuracy and ROC-AUC Comparison")

            chart_data = selected_results.set_index("Model")[
                ["Accuracy", "ROC-AUC"]
            ]

            fig, ax = plt.subplots(figsize=(10, 4.5))
            chart_data.plot(
                kind="bar",
                ax=ax,
                width=0.7
            )

            ax.set_ylabel("Score")
            ax.set_xlabel("")
            ax.set_ylim(0, 1)
            ax.set_title(
                f"{selected_evaluation} · Model Comparison",
                fontweight="bold"
            )
            ax.legend(title="Metric")
            ax.grid(axis="y", linestyle="--", alpha=0.25)
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            plt.xticks(rotation=0)
            plt.tight_layout()

            st.pyplot(fig, width="stretch")
            plt.close(fig)

            st.caption(
                "Accuracy measures the proportion of correct predictions. "
                "ROC-AUC measures how well the model distinguishes home wins "
                "from away wins across classification thresholds."
            )

            with st.expander("View evaluation details"):
                st.write(
                    f"**Training seasons:** {first_result['Training Seasons']}"
                )
                st.write(
                    f"**Testing season:** {first_result['Testing Season']}"
                )
                st.write(
                    "The selected evaluation uses a model trained only on "
                    "the seasons listed above. The testing season is held out "
                    "from that evaluation's training data."
                )

except FileNotFoundError:
    st.warning(
        "Evaluation report not found. Run "
        "`python src/model_training.py` to generate "
        "`reports/model_evaluation_results.csv`."
    )

except Exception as error:
    st.error(f"Unable to load model evaluation results: {error}")


# --------------------------------------------------
# 14. FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        color:#7B8798;
        font-size:12px;
        padding:12px;
    ">
        NBA Game Prediction & Analytics System<br>
        Built with Python · Scikit-learn · XGBoost · Streamlit<br>
        Historical Data: 2022–23 to 2026–27
    </div>
    """,
    unsafe_allow_html=True
)