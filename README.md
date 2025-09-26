CFB Predictor (CFBD + scikit-learn)

Overview
- Pulls historical and current season data from the CollegeFootballData (CFBD) API
- Trains a calibrated logistic regression model to predict home-team win probabilities
- Outputs predictions for a target year/week and saves them to `picks.csv`

Prerequisites
- Python 3.10+ (3.12 tested)
- CFBD API bearer token (free at https://collegefootballdata.com/key)

Setup
- Create and activate a virtual environment:
  - `python -m venv .venv`
  - `source .venv/bin/activate`
- Install dependencies:
  - `pip install -r requirements.txt`
- Add your API token to `.env` in the project root:
  - `BEARER_TOKEN=YOUR_CFBD_TOKEN_HERE`
- SSL note: the app uses `certifi` automatically to avoid common macOS SSL issues. No extra setup required.

Usage
- Train on a range of seasons and predict a future week:
  - `python pred.py --train-start 2015 --train-end 2024 --predict-year 2025 --predict-week 5`
- The script prints a sorted table of matchups and creates `picks.csv` with full results.

Output
- Console and CSV columns include:
  - `season`, `week`, `home`, `away`, `elo_diff`, `talent_diff`, `home_field`, `home_win_prob`, `pick`
- `picks.csv` is overwritten each run and is ignored by git per `.gitignore`.

Model details
- Features: Elo difference, talent difference, and a home-field indicator
- Pipeline: `SimpleImputer(strategy="median")` → `StandardScaler` → `CalibratedClassifierCV(LogisticRegression)`
- Talent ratings: if the current year’s talent is unavailable, the code falls back to the prior year.

Troubleshooting
- Missing or invalid token:
  - Ensure `.env` contains `BEARER_TOKEN` and it’s valid.
- SSL errors:
  - The app sets CA certs via `certifi`; if issues persist, ensure your venv has `certifi` installed.
- No games found message:
  - CFBD may not have scheduled/unplayed games for that week or Elo is unavailable yet.

Notes
- `.gitignore` excludes `.env`, virtualenv folders, and common data artifacts (`*.csv`, `*.xlsx`).
- For a different week/year, just change the CLI arguments.
