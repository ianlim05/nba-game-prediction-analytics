import pandas as pd
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT_DIR / "data" / "processed" / "nba_team_features.csv"
OUTPUT_PATH = ROOT_DIR / "data" / "processed" / "nba_model_dataset.csv"

df = pd.read_csv(INPUT_PATH)

# Separate home and away team records
home = df[df["VENUE"] == "Home"].copy()
away = df[df["VENUE"] == "Away"].copy()

# Verify that each game has exactly one home and one away record
venue_counts = df.groupby(["GAME_ID", "VENUE"]).size().unstack(fill_value=0)

valid_game_ids = venue_counts[
    (venue_counts["Home"] == 1) &
    (venue_counts["Away"] == 1)
].index

home = home[home["GAME_ID"].isin(valid_game_ids)].copy()
away = away[away["GAME_ID"].isin(valid_game_ids)].copy()

# Pre-game feature columns
feature_columns = [
    "LAST_5_PTS",
    "LAST_10_PTS",
    "LAST_5_REB",
    "LAST_10_REB",
    "LAST_5_AST",
    "LAST_10_AST",
    "LAST_5_TOV",
    "LAST_10_TOV",
    "LAST_5_FG_PCT",
    "LAST_10_FG_PCT",
    "LAST_5_FG3_PCT",
    "LAST_10_FG3_PCT",
    "LAST_5_FT_PCT",
    "LAST_10_FT_PCT",
    "LAST_5_PLUS_MINUS",
    "LAST_10_PLUS_MINUS",
    "LAST_5_WIN",
    "LAST_10_WIN",
    "REST_DAYS"
]

# Select home and away features
home_features = home[
    ["GAME_ID", "GAME_DATE", "SEASON", "WIN"] + feature_columns
].copy()

away_features = away[
    ["GAME_ID", "WIN"] + feature_columns
].copy()

# Rename features
home_features = home_features.rename(columns={
    column: f"HOME_{column}" for column in feature_columns
})

away_features = away_features.rename(columns={
    column: f"AWAY_{column}" for column in feature_columns
})

home_features = home_features.rename(columns={"WIN": "HOME_WIN"})
away_features = away_features.rename(columns={"WIN": "AWAY_WIN"})

# Merge into one record per game
games = home_features.merge(
    away_features,
    on="GAME_ID",
    how="inner",
    validate="one_to_one"
)

# Validate target values
games["HOME_WIN"] = pd.to_numeric(games["HOME_WIN"], errors="coerce")
games["AWAY_WIN"] = pd.to_numeric(games["AWAY_WIN"], errors="coerce")

games = games.dropna(subset=["HOME_WIN", "AWAY_WIN"]).copy()

# Keep only valid complementary results
games = games[
    games["HOME_WIN"].isin([0, 1]) &
    games["AWAY_WIN"].isin([0, 1]) &
    (games["HOME_WIN"] + games["AWAY_WIN"] == 1)
].copy()

games["HOME_WIN"] = games["HOME_WIN"].astype(int)
games["AWAY_WIN"] = games["AWAY_WIN"].astype(int)

# Remove games without sufficient historical features
required_features = (
    [f"HOME_{column}" for column in feature_columns] +
    [f"AWAY_{column}" for column in feature_columns]
)

games = games.dropna(subset=required_features)

# Sort chronologically
games = games.sort_values(
    ["GAME_DATE", "GAME_ID"]
).reset_index(drop=True)

# Final validation
assert games["GAME_ID"].is_unique, "Duplicate games found!"
assert games["HOME_WIN"].isin([0, 1]).all()
assert (games["HOME_WIN"] + games["AWAY_WIN"] == 1).all()

# Save dataset
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
games.to_csv(OUTPUT_PATH, index=False)

print("Model dataset preparation completed!")

print("\nDataset shape:", games.shape)
print("Unique games:", games["GAME_ID"].nunique())

print("\nSeason distribution:")
print(games["SEASON"].value_counts().sort_index())

print("\nHome wins:", games["HOME_WIN"].sum())
print("Away wins:", (games["HOME_WIN"] == 0).sum())

print("\nTarget distribution:")
print(games["HOME_WIN"].value_counts())

print("\nMissing values:", games.isna().sum().sum())

print("\nDate range:")
print("Earliest:", games["GAME_DATE"].min())
print("Latest:", games["GAME_DATE"].max())

print("\nDataset preview:")
print(games.head().to_string(index=False))

print("\nSaved to:", OUTPUT_PATH)