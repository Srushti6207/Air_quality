"""
Air Quality Prediction — Flask web app with in-file model training.

Run: python app.py
Dependencies: flask, pandas, scikit-learn (and numpy, installed with sklearn).

Place air_quality_health_impact_data.csv in the same folder as this file.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
from flask import Flask, request, render_template_string
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------------------
# Paths and column names expected in the CSV
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
CSV_FILENAME = "air_quality_health_impact_data.csv"
CSV_PATH = BASE_DIR / CSV_FILENAME

# Features used to predict AQI (and health class)
FEATURE_COLUMNS = ["PM10", "PM2_5", "NO2", "SO2", "O3"]
TARGET_AQI = "AQI"
TARGET_HEALTH = "HealthImpactClass"


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strip whitespace and map common alternate names to the names we train on.
    Helps if the CSV uses e.g. 'PM2.5' instead of 'PM2_5'.
    """
    rename_map = {}
    cleaned = {c.strip(): c for c in df.columns}
    for raw_name, original in cleaned.items():
        key = raw_name.lower().replace(" ", "")
        if key in ("pm2.5", "pm2_5", "pm25"):
            rename_map[original] = "PM2_5"
        elif key == "pm10":
            rename_map[original] = "PM10"
        elif key == "no2":
            rename_map[original] = "NO2"
        elif key == "so2":
            rename_map[original] = "SO2"
        elif key == "o3":
            rename_map[original] = "O3"
        elif key in ("aqi",):
            rename_map[original] = "AQI"
        elif key in ("healthimpactclass", "health_impact_class"):
            rename_map[original] = "HealthImpactClass"
    out = df.rename(columns=rename_map)
    return out


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load the air quality CSV and return a cleaned dataframe."""
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Missing dataset: {csv_path}\n"
            f"Add '{CSV_FILENAME}' next to app.py (same folder)."
        )
    df = pd.read_csv(csv_path)
    df = normalize_column_names(df)

    missing = [c for c in FEATURE_COLUMNS + [TARGET_AQI, TARGET_HEALTH] if c not in df.columns]
    if missing:
        raise ValueError(
            f"CSV is missing required column(s): {missing}. "
            f"Found columns: {list(df.columns)}"
        )

    # Drop rows with invalid numeric data in needed columns
    df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_AQI, TARGET_HEALTH])
    for col in FEATURE_COLUMNS + [TARGET_AQI]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[TARGET_HEALTH] = pd.to_numeric(df[TARGET_HEALTH], errors="coerce")
    df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_AQI, TARGET_HEALTH])

    if len(df) < 10:
        raise ValueError("Not enough clean rows to train (need at least 10).")

    return df.reset_index(drop=True)


def train_models(df: pd.DataFrame):
    """
    Step 1: Pick feature matrix X and targets (AQI and HealthImpactClass).
    Step 2: Split into 80% train / 20% test (same rows for both targets).
    Step 3: Fit LinearRegression on AQI (regression).
    Step 4: Fit DecisionTreeClassifier on HealthImpactClass (0/1 labels).
    Returns trained models and a short metrics summary printed at startup.
    """
    X = df[FEATURE_COLUMNS]
    y_aqi = df[TARGET_AQI]
    y_health = df[TARGET_HEALTH].astype(int)

    # 80% train, 20% test — same split for both targets so results are comparable
    try:
        (
            X_train,
            X_test,
            y_aqi_train,
            y_aqi_test,
            y_health_train,
            y_health_test,
        ) = train_test_split(
            X,
            y_aqi,
            y_health,
            test_size=0.2,
            random_state=42,
            stratify=y_health,
        )
    except ValueError:
        # Stratify can fail if a class is too rare; fall back to unstratified split
        X_train, X_test, y_aqi_train, y_aqi_test, y_health_train, y_health_test = (
            train_test_split(
                X,
                y_aqi,
                y_health,
                test_size=0.2,
                random_state=42,
            )
        )

    # AQI: Linear Regression (interpretable, fast)
    aqi_model = LinearRegression()
    aqi_model.fit(X_train, y_aqi_train)
    aqi_pred = aqi_model.predict(X_test)
    aqi_r2 = r2_score(y_aqi_test, aqi_pred)
    aqi_mae = mean_absolute_error(y_aqi_test, aqi_pred)

    # Health impact: Decision Tree classifier (predicts 0 or 1)
    health_model = DecisionTreeClassifier(max_depth=6, random_state=42)
    health_model.fit(X_train, y_health_train)
    health_pred = health_model.predict(X_test)
    health_acc = accuracy_score(y_health_test, health_pred)

    summary = (
        f"Models trained on {len(X_train)} rows, tested on {len(X_test)} rows.\n"
        f"AQI model (Linear Regression) — R²: {aqi_r2:.3f}, MAE: {aqi_mae:.3f}\n"
        f"Health model (Decision Tree) — accuracy: {health_acc:.3f}"
    )
    return aqi_model, health_model, summary


# ---------------------------------------------------------------------------
# Train once when the app starts (small dataset; fine for learning projects)
# ---------------------------------------------------------------------------
_dataframe = load_dataset(CSV_PATH)
aqi_model, health_model, _training_summary = train_models(_dataframe)
print(_training_summary)

app = Flask(__name__)


def parse_pollutant_inputs(form) -> tuple[dict[str, float] | None, list[str]]:
    """
    Read PM10, PM2_5, NO2, SO2, O3 from the form.
    Returns (values_dict, error_messages). values_dict is None if any error.
    """
    errors: list[str] = []
    values: dict[str, float] = {}

    for field in FEATURE_COLUMNS:
        raw = (form.get(field) or "").strip()
        if raw == "":
            errors.append(f"{field} is required.")
            continue
        try:
            x = float(raw)
        except ValueError:
            errors.append(f"{field} must be a number.")
            continue
        if not math.isfinite(x):
            errors.append(f"{field} must be a finite number.")
            continue
        if x < 0:
            errors.append(f"{field} cannot be negative.")
            continue
        values[field] = x

    return (values if not errors else None, errors)


# Single-page HTML: form + optional results + light styling (no separate template file)
PAGE_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Air Quality Prediction</title>
  <style>
    :root {
      --bg: #f4f7fb;
      --card: #ffffff;
      --text: #1a2233;
      --muted: #5c6b7f;
      --accent: #2563eb;
      --accent-hover: #1d4ed8;
      --border: #e2e8f0;
      --ok: #0f766e;
      --warn: #b45309;
    }
    * { box-sizing: border-box; }
    body {
      font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
      margin: 0;
      padding: 2rem 1rem 3rem;
      line-height: 1.5;
    }
    .wrap { max-width: 520px; margin: 0 auto; }
    h1 { font-size: 1.5rem; margin: 0 0 0.25rem; }
    .sub { color: var(--muted); font-size: 0.95rem; margin-bottom: 1.25rem; }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.25rem 1.35rem;
      box-shadow: 0 8px 24px rgba(15, 23, 42, 0.06);
    }
    label {
      display: block;
      font-size: 0.85rem;
      font-weight: 600;
      margin: 0.75rem 0 0.25rem;
    }
    input[type="text"] {
      width: 100%;
      padding: 0.55rem 0.65rem;
      border: 1px solid var(--border);
      border-radius: 8px;
      font-size: 1rem;
    }
    input[type="text"]:focus {
      outline: 2px solid rgba(37, 99, 235, 0.35);
      border-color: var(--accent);
    }
    .actions { margin-top: 1.25rem; }
    button {
      background: var(--accent);
      color: #fff;
      border: none;
      padding: 0.6rem 1.1rem;
      font-size: 1rem;
      font-weight: 600;
      border-radius: 8px;
      cursor: pointer;
    }
    button:hover { background: var(--accent-hover); }
    .errors {
      background: #fef2f2;
      border: 1px solid #fecaca;
      color: #991b1b;
      padding: 0.75rem 1rem;
      border-radius: 8px;
      margin-bottom: 1rem;
      font-size: 0.9rem;
    }
    .errors ul { margin: 0.35rem 0 0 1.1rem; padding: 0; }
    .result {
      margin-top: 1.25rem;
      padding: 1rem;
      border-radius: 10px;
      background: #ecfdf5;
      border: 1px solid #a7f3d0;
      color: #064e3b;
    }
    .result strong { font-size: 1.15rem; }
    .hint { font-size: 0.8rem; color: var(--muted); margin-top: 1rem; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Air Quality Prediction</h1>
    <p class="sub">Enter pollutant readings to estimate AQI and health impact class.</p>

    <div class="card">
      {% if errors %}
      <div class="errors">
        <strong>Please fix the following:</strong>
        <ul>
          {% for e in errors %}<li>{{ e }}</li>{% endfor %}
        </ul>
      </div>
      {% endif %}

      <form method="post" action="/" novalidate>
        {% for f in feature_columns %}
        <label for="{{ f }}">{{ f }}</label>
        <input type="text" id="{{ f }}" name="{{ f }}" value="{{ values.get(f, '') }}"
               autocomplete="off" placeholder="e.g. 45.2">
        {% endfor %}
        <div class="actions">
          <button type="submit">Predict</button>
        </div>
      </form>

      {% if prediction is not none %}
      <div class="result">
        <div><strong>Predicted AQI:</strong> {{ "%.2f"|format(prediction.aqi) }}</div>
        <div style="margin-top:0.5rem">
          <strong>Health impact class:</strong> {{ prediction.health_label }}
          <span style="color:var(--muted); font-size:0.9rem">
            (model output: {{ prediction.health_class }})
          </span>
        </div>
      </div>
      {% endif %}

      <p class="hint">
        Models: Linear Regression (AQI) and Decision Tree (HealthImpactClass 0/1).
        Training uses {{ row_count }} rows from {{ csv_name }}.
      </p>
    </div>
  </div>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    """Show the form; on POST, validate inputs and show predictions."""
    errors: list[str] = []
    values: dict[str, str] = {f: "" for f in FEATURE_COLUMNS}
    prediction = None

    if request.method == "POST":
        parsed, errs = parse_pollutant_inputs(request.form)
        for f in FEATURE_COLUMNS:
            raw = (request.form.get(f) or "").strip()
            values[f] = raw
        errors = errs

        if parsed is not None:
            # One sample as a 2-D array: shape (1, n_features)
            row = [[parsed[c] for c in FEATURE_COLUMNS]]
            aqi_hat = max(0.0, float(aqi_model.predict(row)[0]))
            health_cls = int(health_model.predict(row)[0])
            health_label = (
                "Better air day (class 0)" if health_cls == 0 else "Higher health concern (class 1)"
            )
            prediction = {
                "aqi": aqi_hat,
                "health_class": health_cls,
                "health_label": health_label,
            }

    return render_template_string(
        PAGE_HTML,
        feature_columns=FEATURE_COLUMNS,
        values=values,
        errors=errors,
        prediction=prediction,
        row_count=len(_dataframe),
        csv_name=CSV_FILENAME,
    )


if __name__ == "__main__":
    # debug=True is convenient for learners; turn off in production
    app.run(host="127.0.0.1", port=5000, debug=True)
