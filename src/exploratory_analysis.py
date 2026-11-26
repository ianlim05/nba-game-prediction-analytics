import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project directories
ROOT_DIR = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT_DIR / "data" / "processed" / "nba_game_level.csv"
REPORT_DIR = ROOT_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
games = pd.read_csv(INPUT_PATH)

# Prepare team-level records
home = pd.DataFrame({
    "GAME_ID": games["GAME_ID"],
    "SEASON": games["SEASON"],
    "TEAM": games["HOME_TEAM_ABBREVIATION"],
    "POINTS": games["HOME_PTS"],
    "OPPONENT_POINTS": games["AWAY_PTS"],
    "WIN": games["HOME_WIN"],
    "VENUE": "Home"
})

away = pd.DataFrame({
    "GAME_ID": games["GAME_ID"],
    "SEASON": games["SEASON"],
    "TEAM": games["AWAY_TEAM_ABBREVIATION"],
    "POINTS": games["AWAY_PTS"],
    "OPPONENT_POINTS": games["HOME_PTS"],
    "WIN": 1 - games["HOME_WIN"],
    "VENUE": "Away"
})

team_games = pd.concat([home, away], ignore_index=True)

# --------------------------------
# 1. Overall team performance
# --------------------------------

team_summary = team_games.groupby("TEAM").agg(
    GAMES_PLAYED=("GAME_ID", "count"),
    WINS=("WIN", "sum"),
    AVG_POINTS=("POINTS", "mean"),
    AVG_OPPONENT_POINTS=("OPPONENT_POINTS", "mean")
).reset_index()

team_summary["WIN_PCT"] = (
    team_summary["WINS"] / team_summary["GAMES_PLAYED"]
)

team_summary["AVG_POINT_DIFFERENCE"] = (
    team_summary["AVG_POINTS"] -
    team_summary["AVG_OPPONENT_POINTS"]
)

team_summary = team_summary.sort_values(
    "WIN_PCT", ascending=False
)

team_summary.to_csv(
    REPORT_DIR / "team_performance_summary.csv",
    index=False
)

print("\nTOP 10 TEAMS BY WIN PERCENTAGE")
print(
    team_summary[
        ["TEAM", "GAMES_PLAYED", "WINS", "WIN_PCT"]
    ].head(10).to_string(index=False)
)

print("\nTOP 10 TEAMS BY AVERAGE POINTS")
print(
    team_summary.sort_values(
        "AVG_POINTS", ascending=False
    )[
        ["TEAM", "AVG_POINTS"]
    ].head(10).to_string(index=False)
)

# --------------------------------
# 2. Home vs Away performance
# --------------------------------

venue_summary = team_games.groupby("VENUE").agg(
    GAMES=("GAME_ID", "count"),
    WINS=("WIN", "sum"),
    AVG_POINTS=("POINTS", "mean")
).reset_index()

venue_summary["WIN_PCT"] = (
    venue_summary["WINS"] / venue_summary["GAMES"]
)

print("\nHOME VS AWAY PERFORMANCE")
print(venue_summary.to_string(index=False))

# --------------------------------
# 3. Season scoring trends
# --------------------------------

season_summary = team_games.groupby("SEASON").agg(
    AVG_POINTS=("POINTS", "mean"),
    AVG_OPPONENT_POINTS=("OPPONENT_POINTS", "mean")
).reset_index()

print("\nAVERAGE SCORING BY SEASON")
print(season_summary.to_string(index=False))

# --------------------------------
# 4. Generate charts
# --------------------------------

sns.set_theme(style="whitegrid")

# Chart 1: Top scoring teams
top_scoring = team_summary.nlargest(10, "AVG_POINTS")

plt.figure(figsize=(10, 6))
sns.barplot(
    data=top_scoring,
    x="AVG_POINTS",
    y="TEAM"
)
plt.title("Top 10 NBA Teams by Average Points")
plt.xlabel("Average Points Per Game")
plt.ylabel("Team")
plt.tight_layout()
plt.savefig(REPORT_DIR / "top_scoring_teams.png")
plt.close()

# Chart 2: Top teams by win percentage
top_winning = team_summary.nlargest(10, "WIN_PCT")

plt.figure(figsize=(10, 6))
sns.barplot(
    data=top_winning,
    x="WIN_PCT",
    y="TEAM"
)
plt.title("Top 10 NBA Teams by Win Percentage")
plt.xlabel("Win Percentage")
plt.ylabel("Team")
plt.tight_layout()
plt.savefig(REPORT_DIR / "top_winning_teams.png")
plt.close()

# Chart 3: Home vs Away win percentage
plt.figure(figsize=(8, 5))
sns.barplot(
    data=venue_summary,
    x="VENUE",
    y="WIN_PCT"
)
plt.title("Home vs Away Win Percentage")
plt.xlabel("Venue")
plt.ylabel("Win Percentage")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig(REPORT_DIR / "home_vs_away.png")
plt.close()

# Chart 4: Average scoring by season
plt.figure(figsize=(8, 5))
sns.lineplot(
    data=season_summary,
    x="SEASON",
    y="AVG_POINTS",
    marker="o"
)
plt.title("Average NBA Points Per Team by Season")
plt.xlabel("Season")
plt.ylabel("Average Points Per Game")
plt.tight_layout()
plt.savefig(REPORT_DIR / "season_scoring_trend.png")
plt.close()

print("\nEDA completed successfully!")
print("Charts and summary saved in:", REPORT_DIR)