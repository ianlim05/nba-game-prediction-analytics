import pandas as pd
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT_DIR / "data" / "raw" / "nba_game_logs.csv"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "nba_game_level.csv"

# Load raw data
df = pd.read_csv(INPUT_PATH)

print("Original dataset:", df.shape)

# Identify home and away teams
df["MATCHUP"] = df["MATCHUP"].str.strip()

df["IS_HOME"] = df["MATCHUP"].str.contains(
    "vs.", case=False, regex=False, na=False
)

df["IS_AWAY"] = df["MATCHUP"].str.contains(
    "@", case=False, regex=False, na=False
)

# Check classification by game
game_summary = df.groupby("GAME_ID").agg(
    home_count=("IS_HOME", "sum"),
    away_count=("IS_AWAY", "sum")
)

# Keep only games with exactly one home and one away team
valid_game_ids = game_summary[
    (game_summary["home_count"] == 1) &
    (game_summary["away_count"] == 1)
].index

excluded_games = len(game_summary) - len(valid_game_ids)

print("Total unique games:", len(game_summary))
print("Valid games:", len(valid_game_ids))
print("Excluded games:", excluded_games)

# Filter valid games
df = df[df["GAME_ID"].isin(valid_game_ids)].copy()

# Separate home and away records
home = df[df["IS_HOME"]].copy()
away = df[df["IS_AWAY"]].copy()

print("Home records:", len(home))
print("Away records:", len(away))

# Select team statistics
stats = [
    "TEAM_ID",
    "TEAM_ABBREVIATION",
    "TEAM_NAME",
    "WL",
    "PTS",
    "FGM",
    "FGA",
    "FG_PCT",
    "FG3M",
    "FG3A",
    "FG3_PCT",
    "FTM",
    "FTA",
    "FT_PCT",
    "OREB",
    "DREB",
    "REB",
    "AST",
    "TOV",
    "STL",
    "BLK",
    "PF",
    "PLUS_MINUS"
]

keys = ["GAME_ID", "GAME_DATE", "SEASON"]

home = home[keys + stats].copy()
away = away[keys + stats].copy()

# Rename columns
home = home.rename(
    columns={col: f"HOME_{col}" for col in stats}
)

away = away.rename(
    columns={col: f"AWAY_{col}" for col in stats}
)

# Merge into one row per game
games = pd.merge(
    home,
    away,
    on=keys,
    how="inner",
    validate="one_to_one"
)

# Create target variable
games["HOME_WIN"] = (
    games["HOME_WL"] == "W"
).astype(int)

# Validate game results
games["RESULT_CHECK"] = (
    ((games["HOME_WL"] == "W") &
     (games["AWAY_WL"] == "L")) |
    ((games["HOME_WL"] == "L") &
     (games["AWAY_WL"] == "W"))
)

# Convert dates
games["GAME_DATE"] = pd.to_datetime(games["GAME_DATE"])

# Sort by date
games = games.sort_values(
    ["GAME_DATE", "GAME_ID"]
).reset_index(drop=True)

# Data validation
print("\nData validation:")

print(
    "Duplicate games:",
    games["GAME_ID"].duplicated().sum()
)

print(
    "Invalid results:",
    (~games["RESULT_CHECK"]).sum()
)

print(
    "Missing values:",
    games.isnull().sum().sum()
)

print("\nGames by season:")
print(games.groupby("SEASON").size().to_string())

# Check result consistency before saving
if games["GAME_ID"].duplicated().any():
    raise ValueError("Duplicate games detected. Dataset not saved.")

if not games["RESULT_CHECK"].all():
    raise ValueError("Invalid game results detected. Dataset not saved.")

if games.empty:
    raise ValueError("No valid games found. Dataset not saved.")

# Save processed dataset
games.to_csv(OUTPUT_PATH, index=False)

# Display summary
print("\nData preparation completed!")

print("Total games:", len(games))
print("Home wins:", games["HOME_WIN"].sum())
print("Away wins:", (games["HOME_WIN"] == 0).sum())

print("\nDate range:")
print(
    f"{games['GAME_DATE'].min()} to "
    f"{games['GAME_DATE'].max()}"
)

print("\nDataset preview:")

print(games[[
    "GAME_ID",
    "GAME_DATE",
    "SEASON",
    "HOME_TEAM_ABBREVIATION",
    "AWAY_TEAM_ABBREVIATION",
    "HOME_PTS",
    "AWAY_PTS",
    "HOME_WIN"
]].head())

print("\nSaved to:", OUTPUT_PATH)