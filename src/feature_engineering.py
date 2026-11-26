import pandas as pd
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

RAW_PATH = ROOT_DIR / "data" / "raw" / "nba_game_logs.csv"
GAME_LEVEL_PATH = ROOT_DIR / "data" / "processed" / "nba_game_level.csv"
OUTPUT_PATH = ROOT_DIR / "data" / "processed" / "nba_team_features.csv"

# Load raw team-game data and valid game-level records
df = pd.read_csv(RAW_PATH)
games = pd.read_csv(GAME_LEVEL_PATH)

df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

print("Original team-game dataset:", df.shape)

# Keep only games included in the validated game-level dataset
valid_game_ids = games["GAME_ID"].unique()

df = df[df["GAME_ID"].isin(valid_game_ids)].copy()

print("Team-game records after filtering:", df.shape)

# Identify home and away teams
df["VENUE"] = "Away"
df.loc[
    df["MATCHUP"].str.contains(
        "vs.", case=False, regex=False, na=False
    ),
    "VENUE"
] = "Home"

# Create a consistent team-game dataset
team_games = df[[
    "GAME_ID",
    "GAME_DATE",
    "SEASON",
    "TEAM_ID",
    "TEAM_ABBREVIATION",
    "MATCHUP",
    "WL",
    "PTS",
    "REB",
    "AST",
    "TOV",
    "FG_PCT",
    "FG3_PCT",
    "FT_PCT",
    "PLUS_MINUS",
    "VENUE"
]].copy()

# Convert win/loss into numeric values
team_games["WIN"] = (team_games["WL"] == "W").astype(int)

# Sort games chronologically for each team
team_games = team_games.sort_values(
    ["TEAM_ID", "GAME_DATE", "GAME_ID"]
).reset_index(drop=True)

# Calculate statistics using previous games only
rolling_columns = [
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

for column in rolling_columns:
    for window in [5, 10]:
        team_games[f"LAST_{window}_{column}"] = (
            team_games.groupby("TEAM_ID")[column]
            .transform(
                lambda values: values.shift(1).rolling(
                    window=window,
                    min_periods=window
                ).mean()
            )
        )

# Calculate days since previous game
team_games["REST_DAYS"] = (
    team_games.groupby("TEAM_ID")["GAME_DATE"]
    .diff()
    .dt.days
)

# Treat long offseason gaps as unavailable rest-day values
# The model's imputer will handle these missing values later.
team_games.loc[
    team_games["REST_DAYS"] > 30,
    "REST_DAYS"
] = float("nan")

# Validate feature dataset
print("\nData validation:")

print(
    "Duplicate team-game records:",
    team_games.duplicated(
        subset=["GAME_ID", "TEAM_ID"]
    ).sum()
)

print(
    "Team-game records:",
    len(team_games)
)

print("\nRecords by season:")
print(team_games.groupby("SEASON").size().to_string())

print("\nRest days summary:")
print(team_games["REST_DAYS"].describe())

# Check duplicate records
if team_games.duplicated(
    subset=["GAME_ID", "TEAM_ID"]
).any():
    raise ValueError("Duplicate team-game records detected.")

# Save processed features
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
team_games.to_csv(OUTPUT_PATH, index=False)

print("\nFeature engineering completed!")

print("Dataset shape:", team_games.shape)

print("\nGenerated rolling features:")
print([
    column for column in team_games.columns
    if column.startswith("LAST_")
])

print("\nMissing values in rolling features:")
print(
    team_games.filter(like="LAST_")
    .isna()
    .sum()
)

print("\nMissing REST_DAYS:", team_games["REST_DAYS"].isna().sum())

print("\nLatest available game:")
print(team_games["GAME_DATE"].max())

print("\nDataset preview:")
print(team_games.tail(10).to_string(index=False))

print("\nSaved to:", OUTPUT_PATH)