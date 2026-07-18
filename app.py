"""
Smart Waste Management using Artificial Intelligence
Main Flask Application

Run:  python app.py
Then open: http://127.0.0.1:5000
"""

import os
import io
import random
from datetime import datetime

from flask import Flask, render_template, request, jsonify, redirect, url_for
from werkzeug.utils import secure_filename

from database.models import db, Bin, CollectionLog, ClassificationLog
from utils.sensor_simulator import simulate_all_bins, simulate_single_bin
from utils.route_optimizer import optimize_route

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

app = Flask(__name__)
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///" + os.path.join(BASE_DIR, "waste_management.db")
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["SECRET_KEY"] = "smart-waste-secret-key"

db.init_app(app)

# -------------------------------------------------------------------
# Lazy-load the trained classifier only when needed (keeps app boot fast
# and lets the app run even before the model has been trained).
# -------------------------------------------------------------------
_classifier = None


def get_classifier():
    global _classifier
    if _classifier is None:
        from models.waste_classifier import WasteClassifier
        _classifier = WasteClassifier()
    return _classifier


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def seed_bins_if_empty():
    """Create some demo bins across a city grid if the DB is empty."""
    if Bin.query.count() > 0:
        return
    demo_bins = [
        {"name": "Bin-A1", "location": "Sector 1 Market", "lat": 25.3176, "lng": 82.9739, "capacity_l": 240},
        {"name": "Bin-A2", "location": "Sector 2 Park", "lat": 25.3200, "lng": 82.9800, "capacity_l": 240},
        {"name": "Bin-A3", "location": "Hostel Block C", "lat": 25.3120, "lng": 82.9700, "capacity_l": 360},
        {"name": "Bin-A4", "location": "Main Gate", "lat": 25.3150, "lng": 82.9755, "capacity_l": 240},
        {"name": "Bin-A5", "location": "Academic Block", "lat": 25.3190, "lng": 82.9720, "capacity_l": 360},
        {"name": "Bin-A6", "location": "Sports Complex", "lat": 25.3230, "lng": 82.9770, "capacity_l": 240},
        {"name": "Bin-A7", "location": "Faculty Quarters", "lat": 25.3100, "lng": 82.9810, "capacity_l": 240},
        {"name": "Bin-A8", "location": "Central Library", "lat": 25.3165, "lng": 82.9735, "capacity_l": 360},
    ]
    for b in demo_bins:
        bin_obj = Bin(
            name=b["name"],
            location=b["location"],
            latitude=b["lat"],
            longitude=b["lng"],
            capacity_liters=b["capacity_l"],
            fill_level=random.randint(10, 50),
            last_updated=datetime.utcnow(),
        )
        db.session.add(bin_obj)
    db.session.commit()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/dashboard")
def dashboard():
    bins = Bin.query.all()
    return render_template("dashboard.html", bins=bins)


# ---------------------- Bin / Sensor APIs ---------------------------

@app.route("/api/bins", methods=["GET"])
def api_get_bins():
    bins = Bin.query.all()
    return jsonify([b.to_dict() for b in bins])


@app.route("/api/bins/<int:bin_id>", methods=["GET"])
def api_get_bin(bin_id):
    b = Bin.query.get_or_404(bin_id)
    return jsonify(b.to_dict())


@app.route("/api/bins/simulate", methods=["POST"])
def api_simulate_sensors():
    """Simulate ultrasonic sensor readings updating fill levels for all bins."""
    bins = Bin.query.all()
    updated = simulate_all_bins(bins)
    db.session.commit()
    return jsonify([b.to_dict() for b in updated])


@app.route("/api/bins/<int:bin_id>/simulate", methods=["POST"])
def api_simulate_single(bin_id):
    b = Bin.query.get_or_404(bin_id)
    simulate_single_bin(b)
    db.session.commit()
    return jsonify(b.to_dict())


@app.route("/api/bins", methods=["POST"])
def api_add_bin():
    data = request.get_json(force=True)
    b = Bin(
        name=data["name"],
        location=data.get("location", ""),
        latitude=float(data["latitude"]),
        longitude=float(data["longitude"]),
        capacity_liters=int(data.get("capacity_liters", 240)),
        fill_level=int(data.get("fill_level", 0)),
        last_updated=datetime.utcnow(),
    )
    db.session.add(b)
    db.session.commit()
    return jsonify(b.to_dict()), 201


# ------------------------ Route Optimization -------------------------

@app.route("/api/route/optimize", methods=["GET"])
def api_optimize_route():
    """
    Returns an optimized collection route (nearest-neighbour heuristic)
    visiting only bins above the fill threshold (default 70%).
    """
    threshold = int(request.args.get("threshold", 70))
    depot_lat = float(request.args.get("depot_lat", 25.3150))
    depot_lng = float(request.args.get("depot_lng", 82.9755))

    bins = Bin.query.filter(Bin.fill_level >= threshold).all()
    route = optimize_route(depot_lat, depot_lng, bins)

    log = CollectionLog(
        route_bin_ids=",".join(str(b["id"]) for b in route),
        num_bins=len(route),
        threshold_used=threshold,
        created_at=datetime.utcnow(),
    )
    db.session.add(log)
    db.session.commit()

    return jsonify({
        "depot": {"lat": depot_lat, "lng": depot_lng},
        "threshold": threshold,
        "stops": route,
        "total_stops": len(route),
    })


# ------------------------ AI Waste Classification ---------------------

@app.route("/classify", methods=["GET", "POST"])
def classify():
    if request.method == "GET":
        return render_template("classify.html", result=None)

    if "image" not in request.files:
        return render_template("classify.html", result=None, error="No file uploaded.")

    file = request.files["image"]
    if file.filename == "" or not allowed_file(file.filename):
        return render_template("classify.html", result=None, error="Please upload a valid image (png/jpg/jpeg).")

    filename = secure_filename(file.filename)
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(save_path)

    clf = get_classifier()
    label, confidence, probs = clf.predict(save_path)

    log = ClassificationLog(
        image_path=os.path.join("uploads", filename),
        predicted_label=label,
        confidence=confidence,
        created_at=datetime.utcnow(),
    )
    db.session.add(log)
    db.session.commit()

    result = {
        "label": label,
        "confidence": round(confidence * 100, 2),
        "probs": probs,
        "image_url": url_for("static", filename=f"uploads/{filename}"),
        "disposal_tip": clf.disposal_tip(label),
    }
    return render_template("classify.html", result=result, error=None)


@app.route("/api/classify", methods=["POST"])
def api_classify():
    """JSON API version of classification (for IoT devices / external clients)."""
    if "image" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["image"]
    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"error": "Invalid file"}), 400

    filename = secure_filename(file.filename)
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(save_path)

    clf = get_classifier()
    label, confidence, probs = clf.predict(save_path)

    return jsonify({
        "label": label,
        "confidence": confidence,
        "probabilities": probs,
        "disposal_tip": clf.disposal_tip(label),
    })


@app.route("/api/stats")
def api_stats():
    total_bins = Bin.query.count()
    critical_bins = Bin.query.filter(Bin.fill_level >= 80).count()
    avg_fill = db.session.query(db.func.avg(Bin.fill_level)).scalar() or 0
    total_classifications = ClassificationLog.query.count()
    return jsonify({
        "total_bins": total_bins,
        "critical_bins": critical_bins,
        "average_fill_level": round(avg_fill, 1),
        "total_classifications": total_classifications,
    })


if __name__ == "__main__":
    with app.app_context():
        db.create_all()
        seed_bins_if_empty()
    app.run(debug=True, host="0.0.0.0", port=5000)
