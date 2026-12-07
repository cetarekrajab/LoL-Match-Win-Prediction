from pathlib import Path

import numpy as np
from flask import Flask, render_template_string, request

from preprocess import StandardScaler
from models import sigmoid

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent
SCALER_PATH = BASE_DIR / "model" / "scaler.npz"
WEIGHTS_PATH = BASE_DIR / "model" / "weights.npz"

FEATURES = {
    "WardsPlacedDiff": ("Wards placed difference", 0.0),
    "WardsDestroyedDiff": ("Wards destroyed difference", 0.0),
    "FirstBloodDiff": ("First blood difference (-1 red, 0 unknown, 1 blue)", 0.0),
    "KillsDiff": ("Kills difference", 0.0),
    "AssistsDiff": ("Assists difference", 0.0),
    "EliteMonstersDiff": ("Elite monsters difference", 0.0),
    "DragonsDiff": ("Dragons difference", 0.0),
    "HeraldsDiff": ("Rift Heralds difference", 0.0),
    "TowersDestroyedDiff": ("Towers destroyed difference", 0.0),
    "AvgLevelDiff": ("Average champion level difference", 0.0),
    "TotalMinionsKilledDiff": ("Minions killed difference", 0.0),
    "TotalJungleMinionsKilledDiff": ("Jungle minions killed difference", 0.0),
    "GoldDiff": ("Total gold difference", 0.0),
    "ExperienceDiff": ("Total experience difference", 0.0),
}

PAGE = r"""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>LoL Win Prediction</title>
  <style>
    body { margin:0; font-family:Arial,sans-serif; background:#101820; color:#f4f6f8; }
    main { max-width:900px; margin:35px auto; padding:24px; }
    h1 { margin-bottom:8px; color:#8ecbff; }
    .sub { color:#b8c4ce; line-height:1.5; }
    form, .result { background:#1b2733; padding:22px; border-radius:14px; margin-top:22px; }
    .grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; }
    label { display:block; font-size:14px; color:#d5e0e8; margin-bottom:7px; }
    input, select { box-sizing:border-box; width:100%; padding:11px; border:1px solid #415466; border-radius:7px; background:#101820; color:#fff; }
    button { margin-top:20px; border:0; border-radius:8px; padding:13px 18px; background:#2879c7; color:white; font-weight:bold; cursor:pointer; }
    button:hover { background:#3694eb; }
    .result { border:1px solid #415466; }
    .winner { font-size:23px; font-weight:bold; margin-bottom:12px; }
    .metrics { display:flex; gap:24px; flex-wrap:wrap; }
    .metric { font-size:16px; }
    .metric strong { display:block; font-size:27px; margin-top:5px; }
    .bar { height:12px; background:#a94444; border-radius:8px; overflow:hidden; margin:16px 0; }
    .bluebar { height:100%; background:#2879c7; }
    .error { background:#6d2929; padding:12px; border-radius:8px; }
    footer { margin-top:20px; color:#aab8c4; font-size:13px; line-height:1.5; }
    @media(max-width:620px) { main { margin:10px auto; padding:15px; } .grid { grid-template-columns:1fr; } }
  </style>
</head>
<body>
<main>
  <h1>League of Legends Win Predictor</h1>
  <p class="sub">Estimate the eventual match outcome using statistics from approximately the 10-minute mark. Enter each difference as <b>Blue team − Red team</b>.</p>

  {% if error %}<p class="error">{{ error }}</p>{% endif %}

  <form method="post">
    <div class="grid">
      {% for name, label, value in fields %}
      <div>
        <label for="{{ name }}">{{ label }}</label>
        <input id="{{ name }}" name="{{ name }}" type="number" step="any" value="{{ value }}" required>
      </div>
      {% endfor %}
      <div>
        <label for="model">Model</label>
        <select id="model" name="model">
          <option value="nn" {% if selected_model == 'nn' %}selected{% endif %}>Neural network</option>
          <option value="lr" {% if selected_model == 'lr' %}selected{% endif %}>Logistic regression</option>
        </select>
      </div>
    </div>
    <button type="submit">Predict match outcome</button>
  </form>

  {% if prediction %}
  <section class="result">
    <div class="winner">{{ prediction.winner }}</div>
    <div class="metrics">
      <div class="metric">Blue team probability<strong>{{ prediction.blue }}%</strong></div>
      <div class="metric">Red team probability<strong>{{ prediction.red }}%</strong></div>
    </div>
    <div class="bar"><div class="bluebar" style="width:{{ prediction.blue }}%"></div></div>
    <p>Model: {{ prediction.model }}</p>
    <p class="sub">Probabilities are estimates, not guarantees. This app predicts from in-game statistics and is not a pre-match predictor.</p>
  </section>
  {% endif %}
  <footer>The app expects blue-minus-red differences, not raw team totals.</footer>
</main>
</body>
</html>
"""

def load_artifacts():
    scaler = StandardScaler.load(SCALER_PATH)
    archive = np.load(WEIGHTS_PATH, allow_pickle=False)
    weights = {key: archive[key] for key in archive.files}
    return scaler, weights

try:
    SCALER, WEIGHTS = load_artifacts()
    LOAD_ERROR = None
except Exception as exc:
    SCALER, WEIGHTS = None, None
    LOAD_ERROR = str(exc)


def predict_probability(values, model_key):
    # Keep the feature order exactly as saved by the project's scaler.
    names = list(SCALER.names)
    raw = np.asarray([values[name] for name in names], dtype=float)
    raw = np.where(np.isfinite(raw), raw, SCALER.medians_)
    x = (raw - SCALER.mean_) / SCALER.std_

    if model_key == "lr":
        z = x @ WEIGHTS["lr_w"] + WEIGHTS["lr_b"]
        return float(np.asarray(sigmoid(z)).reshape(-1)[0])

    z1 = x @ WEIGHTS["W1"] + WEIGHTS["b1"]
    hidden = np.maximum(z1, 0)
    z2 = hidden @ WEIGHTS["W2"] + WEIGHTS["b2"]
    return float(np.asarray(sigmoid(z2)).reshape(-1)[0])


@app.route("/", methods=["GET", "POST"])
def index():
    if LOAD_ERROR:
        return render_template_string(PAGE, fields=[], prediction=None,
                                      selected_model="nn",
                                      error=("Could not load model files. Ensure app.py is in the project "
                                             "folder beside preprocess.py, models.py, and model/. Details: "
                                             + LOAD_ERROR))
    values = {key: default for key, (_, default) in FEATURES.items()}
    selected_model = "nn"
    prediction = None
    error = None

    if request.method == "POST":
        try:
            for key in FEATURES:
                values[key] = float(request.form[key])
            selected_model = request.form.get("model", "nn")
            if selected_model not in {"nn", "lr"}:
                selected_model = "nn"
            p_blue = min(max(predict_probability(values, selected_model), 0.0), 1.0)
            p_red = 1.0 - p_blue
            prediction = {
                "winner": "Predicted winner: Blue team" if p_blue >= 0.5 else "Predicted winner: Red team",
                "blue": round(p_blue * 100, 2),
                "red": round(p_red * 100, 2),
                "model": "Neural network" if selected_model == "nn" else "Logistic regression",
            }
        except Exception as exc:
            error = f"Prediction failed: {exc}"

    fields = [(key, label, values[key]) for key, (label, _) in FEATURES.items()]
    return render_template_string(PAGE, fields=fields, prediction=prediction,
                                  selected_model=selected_model, error=error)


if __name__ == "__main__":
    # Run locally at http://127.0.0.1:5000
    app.run(debug=True)
