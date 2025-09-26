


import os
import sys
import argparse
import datetime as dt
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
import certifi

import cfbd
from cfbd.rest import ApiException

from dotenv import load_dotenv

load_dotenv() 

# Ensure a valid CA bundle is available for HTTPS requests
try:
    _ca = certifi.where()
    os.environ.setdefault("SSL_CERT_FILE", _ca)
    os.environ.setdefault("REQUESTS_CA_BUNDLE", _ca)
except Exception:
    pass

# Setup API
def make_client() -> cfbd.ApiClient:
    token = os.environ.get("BEARER_TOKEN")
    if not token:
        raise RuntimeError("BEARER_TOKEN environment variable is not set.")
    cfg = cfbd.Configuration(access_token=token)
    # Attach certifi CA bundle to the HTTP client
    try:
        cfg.ssl_ca_cert = certifi.where()
    except Exception:
        pass
    return cfbd.ApiClient(cfg)


# Pull Data -> These functions I setup where pretty easy, the api documentation basically writes them out just had to organize
#Added fallbacks for elo ratings in case they are missing for a game
def get_fbs_set(api: cfbd.ApiClient, year: int) -> set:
    teams_api = cfbd.TeamsApi(api)
    teams = teams_api.get_fbs_teams(year=year)
    return {t.school for t in teams}

def get_talent_map(api: cfbd.ApiClient, year: int) -> dict:
    teams_api = cfbd.TeamsApi(api)
    tl = teams_api.get_talent(year=year)

    if not tl:
        try:
            prev = teams_api.get_talent(year=year - 1)
            tl = prev or []
        except Exception:
            tl = tl or []
    return {t.team: t.talent for t in tl}

def fetch_games_with_elo(api: cfbd.ApiClient, year: int, season_type: str) -> List[cfbd.Game]:
    games_api = cfbd.GamesApi(api)
    games = games_api.get_games(year=year, season_type=season_type) # has pre and post game elo
    return games

def elo_fallback(api: cfbd.ApiClient, year: int, week: Optional[int], team: str) -> Optional[float]:
    try:
        ratings_api = cfbd.RatingsApi(api)
        res = ratings_api.get_elo(year=year, week=week, team=team)
        if res:
            return res[0].elo
    except ApiException:
        pass
    return None


# Uses panda to create a dataframe. Then populates it with data from the api.
def build_training_table(
    api: cfbd.ApiClient,
    start_year: int,
    end_year: int,
    season_types: Tuple[str, ...] = ("regular", "postseason"),
) -> pd.DataFrame:
    rows = []
    for yr in range(start_year, end_year + 1):
        fbs = get_fbs_set(api, yr)
        talent = get_talent_map(api, yr)
        for stype in season_types:
            for g in fetch_games_with_elo(api, yr, stype):
                # Skip non-FBS or missing essentials
                if not (g.home_team in fbs and g.away_team in fbs):
                    continue
                if g.home_points is None or g.away_points is None:
                    continue  # only completed games for training

                # pull pregame Elo (fallback if needed)
                h_elo = getattr(g, "home_pregame_elo", None)
                a_elo = getattr(g, "away_pregame_elo", None)
                if h_elo is None or a_elo is None:
                    h_elo = h_elo or elo_fallback(api, yr, g.week, g.home_team)
                    a_elo = a_elo or elo_fallback(api, yr, g.week, g.away_team)
                if h_elo is None or a_elo is None:
                    continue

                row = {
                    "season": yr,
                    "week": g.week,
                    "season_type": stype,
                    "home": g.home_team,
                    "away": g.away_team,
                    "home_points": g.home_points,
                    "away_points": g.away_points,
                    "home_win": int((g.home_points or 0) > (g.away_points or 0)),
                    "elo_diff": float(h_elo) - float(a_elo),
                    "talent_diff": float(talent.get(g.home_team, np.nan)) - float(talent.get(g.away_team, np.nan)),
                    "neutral_site": int(bool(getattr(g, "neutral_site", False))),
                }
                rows.append(row)
    df = pd.DataFrame(rows)
    # Basic cleaning
    # Keep rows with missing features; the pipeline imputer will handle NaNs
    # simple home indicator (0 if neutral, 1 otherwise)
    df["home_field"] = (1 - df["neutral_site"]).astype(int)
    # Time ordering for CV
    df = df.sort_values(["season", "week"]).reset_index(drop=True)
    return df[[
        "season", "week", "home", "away", "home_points", "away_points",
        "home_win", "elo_diff", "talent_diff", "home_field"
    ]]

def build_prediction_table(
    api: cfbd.ApiClient, year: int, week: int, season_type: str = "regular"
) -> pd.DataFrame:
    fbs = get_fbs_set(api, year)
    talent = get_talent_map(api, year)
    games = fetch_games_with_elo(api, year, season_type)
    rows = []
    for g in games:
        # Only future or unplayed games for that week
        if g.week != week:
            continue
        if not (g.home_team in fbs and g.away_team in fbs):
            continue
        if g.home_points is not None or g.away_points is not None:
            continue

        h_elo = getattr(g, "home_pregame_elo", None) or elo_fallback(api, year, week, g.home_team)
        a_elo = getattr(g, "away_pregame_elo", None) or elo_fallback(api, year, week, g.away_team)
        if h_elo is None or a_elo is None:
            continue

        rows.append({
            "season": year,
            "week": week,
            "home": g.home_team,
            "away": g.away_team,
            "elo_diff": float(h_elo) - float(a_elo),
            "talent_diff": float(talent.get(g.home_team, np.nan)) - float(talent.get(g.away_team, np.nan)),
            "neutral_site": int(bool(getattr(g, "neutral_site", False)))
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["home_field"] = (1 - df["neutral_site"]).astype(int)
    return df[["season", "week", "home", "away", "elo_diff", "talent_diff", "home_field"]]


# Train Model
def make_pipeline() -> Pipeline:
    base = LogisticRegression(
        penalty="l2",
        C=1.0,
        solver="liblinear",
        max_iter=200,
        n_jobs=1
    ) # uses logistic regression as base model. Penalty is l2 to avoid overfitting. Liblinear is good for small datasets. Max iter is 200 to ensure convergence.
    clf = CalibratedClassifierCV(base, method="isotonic", cv=3) # uses cross validation to calibrate the model. Isotonic is a non-parametric method that is good for small datasets.
    pipe = Pipeline([ # creates a pipeline that first imputes missing values, then scales the features, then fits the model.
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("clf", clf),
    ])
    return pipe

def timeseries_cv_fit(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> Pipeline: #Orders data for time series cross validation
    # Put into chronological older
    tscv = TimeSeriesSplit(n_splits=5)
    _ = [pipe.set_params for _ in tscv.split(X, y)]
    pipe.fit(X, y)
    return pipe


# CLI creation
def main(argv=None):
    parser = argparse.ArgumentParser(description="CFB Predictor (CFBD + scikit-learn)")
    parser.add_argument("--train-start", type=int, required=True, help="First season year for training (e.g., 2015)")
    parser.add_argument("--train-end", type=int, required=True, help="Last season year for training (e.g., 2024)")
    parser.add_argument("--predict-year", type=int, required=True, help="Season year to predict (e.g., 2025)")
    parser.add_argument("--predict-week", type=int, required=True, help="Week to predict (e.g., 5)")
    args = parser.parse_args(argv)

    with make_client() as api:
        print("Pulling game history")
        train_df = build_training_table(api, args.train_start, args.train_end)

        if train_df.empty:
            raise RuntimeError("No data.")

        X = train_df[["elo_diff", "talent_diff", "home_field"]].copy()
        y = train_df["home_win"].astype(int)

        pipe = make_pipeline()
        pipe = timeseries_cv_fit(pipe, X, y)

        train_probs = pipe.predict_proba(X)[:, 1]
        train_pred = (train_probs >= 0.5).astype(int)
        acc = (train_pred == y.values).mean()
        print(f"Train-period accuracy (naive, for reference only): {acc:.3f}")
        print()

        print(f"Fetching week {args.predict_week} {args.predict_year} matchups")
        pred_df = build_prediction_table(api, args.predict_year, args.predict_week)
        if pred_df.empty:
            print("No games found for that week or Elo unavailable.")
            return 0

        Xp = pred_df[["elo_diff", "talent_diff", "home_field"]].copy()
        probs = pipe.predict_proba(Xp)[:, 1]
        out = pred_df.copy()
        out["home_win_prob"] = probs
        out["pick"] = np.where(out["home_win_prob"] >= 0.5, out["home"], out["away"])

        # Sorted by confidence
        out = out.sort_values("home_win_prob", ascending=False).reset_index(drop=True)
        cols = ["season", "week", "home", "away", "elo_diff", "talent_diff", "home_field", "home_win_prob", "pick"]
        print(out[cols].to_string(index=False))
        out.to_csv("picks.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
