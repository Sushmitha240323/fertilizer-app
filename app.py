# app.py – HarvestGuard Flask App

from flask import (
    Flask, render_template, request, redirect,
    url_for, session, flash, jsonify
)
import joblib
import pandas as pd
import os
from dotenv import load_dotenv
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
import uuid
from gtts import gTTS
from deep_translator import GoogleTranslator   # pip install deep-translator

# -------------------------------------------------
# Environment & Flask setup
# -------------------------------------------------
load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "change_this_secret_in_prod")

# -------------------------------------------------
# ML model & encoders
# -------------------------------------------------
try:
    clf = joblib.load("fertilizer_model.pkl")
    le_soil = joblib.load("le_soil.pkl")
    le_crop = joblib.load("le_crop.pkl")
    le_fert = joblib.load("le_fert.pkl")
    print("✅ Loaded model and encoders.")
except Exception as e:
    print("❌ Error loading model/encoders:", e)
    clf = None
    le_soil = le_crop = le_fert = None

# -------------------------------------------------
# Remarks mapping for each fertilizer
# -------------------------------------------------
remarks_mapping = {
    "Balanced NPK Fertilizer": (
        "Supplies Nitrogen (N), Phosphorus (P) and Potassium (K) in a balanced ratio. "
        "Use based on soil-test recommendations and crop stage. Avoid over-application "
        "to prevent nutrient leaching and lodging."
    ),

    "Compost": (
        "Rich in organic matter; improves soil structure, water-holding capacity and "
        "microbial activity. Apply during land preparation or as a basal dose and "
        "incorporate well into the topsoil."
    ),

    "DAP": (
        "Di-Ammonium Phosphate – high in Phosphorus and Nitrogen. Ideal as a basal "
        "dose at sowing or transplanting. Do not place in direct contact with seeds; "
        "maintain a small gap to avoid seed injury."
    ),

    "General Purpose Fertilizer": (
        "Multi-nutrient formulation suited for many field and horticultural crops. "
        "Use for maintenance doses when soil fertility is moderate. Always follow the "
        "recommended rate on the label or local extension guidelines."
    ),

    "Gypsum": (
        "Source of Calcium and Sulphur and helps reclaim sodic/alkaline soils. "
        "Apply to the soil surface and incorporate lightly. Particularly useful for "
        "groundnut and other calcium-loving crops."
    ),

    "Lime": (
        "Used to correct soil acidity (low pH) and improve nutrient availability. "
        "Apply only based on soil-test report and mix thoroughly into the top 15–20 cm "
        "soil. Do not apply together with urea or DAP; keep a gap of 1–2 weeks."
    ),

    "Muriate of Potash": (
        "High-analysis Potassium (K) fertilizer. Important for grain filling, root "
        "development and drought tolerance. Avoid excessive use in saline soils and "
        "keep away from seeds and young roots; preferably apply as basal or early "
        "top dressing and incorporate into soil."
    ),

    "Organic Fertilizer": (
        "Includes farmyard manure, vermicompost and other organic products. Enhances "
        "long-term soil health and microbial activity. Apply larger quantities but at "
        "lesser frequency, preferably before planting."
    ),

    "Urea": (
        "Concentrated Nitrogen source (46% N). Apply in 2–3 split doses rather than "
        "a single heavy application. Incorporate or apply just before irrigation to "
        "minimize volatilization losses."
    ),

    "Water Retaining Fertilizer": (
        "Often combined with water-retention polymers or conditioners that help soil "
        "hold moisture. Useful in light/sandy soils and drought-prone areas. Apply in "
        "the root zone and cover with soil to maximize benefit."
    ),
}

# -------------------------------------------------
# Optional dataset for remarks (fertilizer_dataset.csv) – not required
# -------------------------------------------------
fertilizer_data = None
try:
    if os.path.exists("fertilizer_dataset.csv"):
        fertilizer_data = pd.read_csv("fertilizer_dataset.csv")
        fertilizer_data.columns = [c.strip() for c in fertilizer_data.columns]
        print("✅ Loaded fertilizer_dataset.csv with columns:", fertilizer_data.columns)
    else:
        print("ℹ️ fertilizer_dataset.csv not found – will only use remarks_mapping.")
except Exception as e:
    print("❌ Error loading fertilizer_dataset.csv:", e)
    fertilizer_data = None


def get_dataset_remark(fert_name: str) -> str | None:
    """
    Return remark string from fertilizer_dataset.csv if possible, else None.
    Matching is case-insensitive on fertilizer name.
    """
    global fertilizer_data
    if fertilizer_data is None:
        return None

    try:
        # candidate fertilizer-name column
        name_col = None
        for c in fertilizer_data.columns:
            cl = c.lower()
            if "fert" in cl or ("name" in cl and "remark" not in cl):
                name_col = c
                break

        # candidate remarks column
        remarks_col = None
        for c in fertilizer_data.columns:
            cl = c.lower()
            if "remark" in cl or "note" in cl or "guidance" in cl:
                remarks_col = c
                break

        if not name_col or not remarks_col:
            return None

        mask = fertilizer_data[name_col].astype(str).str.strip().str.lower() == fert_name.strip().lower()
        row = fertilizer_data[mask]
        if row.empty:
            return None

        return str(row[remarks_col].values[0])
    except Exception as e:
        print("Error in get_dataset_remark:", e)
        return None


# -------------------------------------------------
# TTS folder
# -------------------------------------------------
TTS_FOLDER = os.path.join("static", "tts")
os.makedirs(TTS_FOLDER, exist_ok=True)

# -------------------------------------------------
# Simple user system (demo)
# -------------------------------------------------
users = {
    "admin": generate_password_hash("password123")
}


def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not session.get("user"):
            flash("Please log in to access that page.", "warning")
            return redirect(url_for("login"))
        return fn(*args, **kwargs)
    return wrapper


# -------------------------------------------------
# Routes: auth & dashboard
# -------------------------------------------------
@app.route("/")
def root():
    if session.get("user"):
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if username in users and check_password_hash(users[username], password):
            session["user"] = username
            flash("Logged in successfully.", "success")
            return redirect(url_for("dashboard"))
        else:
            flash("Invalid username or password.", "danger")
            return render_template("login.html", username=username)

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.pop("user", None)
    flash("Logged out successfully.", "info")
    return redirect(url_for("login"))


@app.route("/dashboard")
@login_required
def dashboard():
    return render_template("dashboard.html", user=session.get("user"))


# -------------------------------------------------
# Fertilizer recommender
# -------------------------------------------------
@app.route("/fert_recommender", methods=["GET"])
@login_required
def fert_recommender():
    soil_options = []
    crop_options = []
    try:
        if le_soil is not None:
            soil_options = list(le_soil.classes_)
        if le_crop is not None:
            crop_options = list(le_crop.classes_)
    except Exception as e:
        print("Error loading soil/crop options:", e)

    return render_template(
        "fert_form.html",
        soil_options=soil_options,
        crop_options=crop_options
    )


@app.route("/predict", methods=["POST"])
@login_required
def predict():
    """
    Predict fertilizer and return result page with remarks.
    This route should NEVER leave you with a blank page.
    """
    try:
        if clf is None or le_soil is None or le_crop is None or le_fert is None:
            raise RuntimeError("Model or encoders not loaded.")

        # 1) Read form values
        temp = float(request.form['Temperature'])
        moisture = float(request.form['Moisture'])
        rainfall = float(request.form['Rainfall'])
        ph = float(request.form['PH'])
        n = float(request.form['Nitrogen'])
        p = float(request.form['Phosphorous'])
        k = float(request.form['Potassium'])
        carbon = float(request.form['Carbon'])
        soil = request.form['Soil']
        crop = request.form['Crop']

        # 2) Encode categorical values
        soil_encoded = le_soil.transform([soil])[0]
        crop_encoded = le_crop.transform([crop])[0]

        # 3) Input dataframe (same order as training)
        input_data = pd.DataFrame(
            [[temp, moisture, rainfall, ph, n, p, k, carbon, soil_encoded, crop_encoded]],
            columns=['Temperature', 'Moisture', 'Rainfall', 'PH',
                     'Nitrogen', 'Phosphorous', 'Potassium', 'Carbon',
                     'Soil', 'Crop']
        )

        # 4) Predict fertilizer
        fert_encoded = clf.predict(input_data)[0]
        fert_name = le_fert.inverse_transform([fert_encoded])[0]

        # 5) Get remarks
        remarks = None

        # From dataset if available
        dataset_remark = get_dataset_remark(fert_name)
        if dataset_remark:
            remarks = dataset_remark

        # Fallback to mapping
        if not remarks:
            remarks = remarks_mapping.get(
                fert_name,
                "No specific remarks found in dataset. Default guidelines applied."
            )

        # 6) Render result page
        return render_template("result.html", fertilizer=fert_name, remarks=remarks)

    except Exception as e:
        print("❌ Error in /predict:", e)
        flash(f"Error predicting fertilizer: {e}", "danger")
        return redirect(url_for("fert_recommender"))




# -------------------------------------------------
# Run app
# -------------------------------------------------
if __name__ == "__main__":
    print("FLASK_SECRET_KEY set:", bool(os.getenv("FLASK_SECRET_KEY")))

    app.run(debug=True)
