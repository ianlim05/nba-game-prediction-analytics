import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import leaguegamelog


# Project directories
ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = RAW_DIR / "nba_game_logs.csv"
TEMP_PATH = RAW_DIR / "nba_game_logs_temp.csv"

# Current season to update
CURRENT_SEASON = "2026-27"

# API retry settings
MAX_RETRIES = 3
RETRY_DELAY = 5

# Required columns
REQUIRED_COLUMNS = [
    "GAME_ID",
    "GAME_DATE",
    "TEAM_ID",
    "SEASON"
]


def collect_current_season():
    """Download current-season NBA team game logs."""

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            print(
                f"\nCollecting NBA data for {CURRENT_SEASON} "
                f"(Attempt {attempt}/{MAX_RETRIES})..."
            )

            game_log = leaguegamelog.LeagueGameLog(
                season=CURRENT_SEASON,
                season_type_all_star="Regular Season",
                player_or_team_abbreviation="T",
                timeout=90
            )

            df = game_log.get_data_frames()[0]

            if df.empty:
                raise ValueError("NBA API returned an empty dataset.")

            df["SEASON"] = CURRENT_SEASON

            # Validate required columns
            missing_columns = [
                col for col in REQUIRED_COLUMNS
                if col not in df.columns
            ]

            if missing_columns:
                raise ValueError(
                    f"Missing columns: {missing_columns}"
                )

            # Standardise identifiers
            df["GAME_ID"] = df["GAME_ID"].astype(str)
            df["TEAM_ID"] = df["TEAM_ID"].astype(str)

            # Check duplicate team-game records
            duplicates = df.duplicated(
                subset=["GAME_ID", "TEAM_ID"]
            ).sum()

            if duplicates > 0:
                raise ValueError(
                    f"Found {duplicates} duplicate team-game records."
                )

            print(
                f"Successfully collected {len(df):,} "
                "team-game records."
            )

            return df

        except Exception as error:
            print(f"Collection failed: {error}")

            if attempt < MAX_RETRIES:
                print(f"Retrying in {RETRY_DELAY} seconds...")
                time.sleep(RETRY_DELAY)

    raise RuntimeError(
        f"Unable to collect {CURRENT_SEASON} data "
        f"after {MAX_RETRIES} attempts."
    )


def update_dataset():
    """Replace current-season records and preserve historical data."""

    if not OUTPUT_PATH.exists():
        raise FileNotFoundError(
            f"Existing dataset not found: {OUTPUT_PATH}"
        )

    # Load existing dataset
    existing_data = pd.read_csv(
        OUTPUT_PATH,
        dtype={
            "GAME_ID": str,
            "TEAM_ID": str
        }
    )

    if "SEASON" not in existing_data.columns:
        raise ValueError("Existing dataset has no SEASON column.")

    existing_data["SEASON"] = existing_data["SEASON"].astype(str)

    print("\nExisting dataset loaded.")
    print(f"Existing records: {len(existing_data):,}")

    # Collect latest current-season data
    current_data = collect_current_season()

    # Remove old current-season records
    historical_data = existing_data[
        existing_data["SEASON"] != CURRENT_SEASON
    ].copy()

    # Combine historical and updated current-season data
    updated_data = pd.concat(
        [historical_data, current_data],
        ignore_index=True,
        sort=False
    )

    # Standardise identifiers before duplicate validation
    updated_data["GAME_ID"] = updated_data["GAME_ID"].astype(str)
    updated_data["TEAM_ID"] = updated_data["TEAM_ID"].astype(str)

    duplicates = updated_data.duplicated(
        subset=["GAME_ID", "TEAM_ID"]
    ).sum()

    if duplicates > 0:
        raise ValueError(
            f"Updated dataset contains {duplicates} duplicate records."
        )

    # Validate current-season records
    if not (updated_data["SEASON"] == CURRENT_SEASON).any():
        raise ValueError("Current-season records are missing.")

    # Sort records
    updated_data = updated_data.sort_values(
        by=["GAME_DATE", "GAME_ID", "TEAM_ID"]
    ).reset_index(drop=True)

    # Save to temporary file first
    updated_data.to_csv(TEMP_PATH, index=False)

    # Replace original file only after successful save
    TEMP_PATH.replace(OUTPUT_PATH)

    print("\nNBA data update completed!")
    print(f"Total records: {len(updated_data):,}")
    print(f"Duplicate records: {duplicates}")
    print(f"Saved to: {OUTPUT_PATH}")

    print("\nRecords by season:")
    print(
        updated_data.groupby("SEASON")
        .size()
        .to_string()
    )

    print("\nDate range:")
    print(
        f"{updated_data['GAME_DATE'].min()} to "
        f"{updated_data['GAME_DATE'].max()}"
    )


if __name__ == "__main__":
    try:
        update_dataset()

    except Exception as error:
        print("\nDATA UPDATE FAILED")
        print(error)
        print("The original dataset has NOT been intentionally overwritten.")
        raise SystemExit(1)

    finally:
        if TEMP_PATH.exists():
            TEMP_PATH.unlink()