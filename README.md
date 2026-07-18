# Smart Waste Management using Artificial Intelligence

A full-stack demo system for AI-driven smart waste management:

- **IoT sensor simulation** — ultrasonic fill-level readings for each bin
- **AI waste classification** — CNN (MobileNetV2 transfer learning) that classifies
  an uploaded photo as `organic`, `recyclable`, or `hazardous`, with disposal guidance
- **Route optimization** — nearest-neighbour heuristic that computes the shortest
  collection route for bins above a chosen fill threshold
- **Live web dashboard** — Leaflet map + bin status cards + stats, built with Flask

---

## 1. Project Structure

```
smart-waste-management/
├── app.py                     # Main Flask application (routes + API)
├── requirements.txt
├── database/
│   └── models.py              # SQLAlchemy models: Bin, CollectionLog, ClassificationLog
├── models/
│   ├── waste_classifier.py    # Loads trained CNN or falls back to heuristic classifier
│   └── train_model.py         # Script to train the real CNN on your own dataset
├── utils/
│   ├── sensor_simulator.py    # Simulates ultrasonic sensor readings
│   └── route_optimizer.py     # Nearest-neighbour route optimization (haversine distance)
├── templates/                 # Jinja2 HTML templates (Flask)
│   ├── base.html
│   ├── index.html
│   ├── dashboard.html
│   └── classify.html
├── static/
│   ├── css/style.css
│   ├── js/dashboard.js
│   └── uploads/               # Uploaded waste images get stored here
└── dataset_sample/             # Empty folders showing expected dataset layout for training
    ├── organic/
    ├── recyclable/
    └── hazardous/
```

## 2. Setup

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# Note: tensorflow is only required if you want to train/run the real CNN.
# Without it, the app still runs fully end-to-end using a lightweight
# heuristic classifier fallback (see models/waste_classifier.py).
```

## 3. Run the application

```bash
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

- `/` — Home page, project overview
- `/dashboard` — Live bin map, fill levels, simulate sensors, optimize route
- `/classify` — Upload a waste photo and get an AI classification

## 4. Training the real CNN model (optional but recommended for your report)

By default, the app works out-of-the-box using a simple heuristic
classifier (based on average image color/brightness) so you can demo
the *entire pipeline* without needing a GPU or a dataset first.

To train the actual deep learning model:

1. Download a public dataset, e.g.:
   - **TrashNet** (Kaggle)
   - **Garbage Classification Dataset** (Kaggle)
2. Arrange images into this folder structure:
   ```
   dataset/
     organic/
       img1.jpg ...
     recyclable/
       img1.jpg ...
     hazardous/
       img1.jpg ...
   ```
3. Run:
   ```bash
   python models/train_model.py --data_dir dataset --epochs 15 --fine_tune_epochs 5
   ```
4. This produces `models/waste_model.h5`. On the next run of `app.py`,
   `waste_classifier.py` will automatically detect and load it, switching
   the app from heuristic mode to real CNN inference.

## 5. REST API Reference

| Method | Endpoint                         | Description                                   |
|--------|-----------------------------------|------------------------------------------------|
| GET    | `/api/bins`                       | List all bins with fill levels                 |
| GET    | `/api/bins/<id>`                  | Get a single bin                                |
| POST   | `/api/bins`                       | Add a new bin (JSON body)                       |
| POST   | `/api/bins/simulate`              | Simulate sensor updates for all bins            |
| POST   | `/api/bins/<id>/simulate`         | Simulate sensor update for one bin              |
| GET    | `/api/route/optimize?threshold=70`| Get optimized collection route                  |
| POST   | `/api/classify`                   | Classify an uploaded image (multipart/form-data)|
| GET    | `/api/stats`                      | Summary statistics for the dashboard            |

Example: classify an image via curl
```bash
curl -X POST -F "image=@sample.jpg" http://127.0.0.1:5000/api/classify
```

## 6. How each AI/ML concept maps to the project (for your report/viva)

| Concept                     | Where implemented                                      |
|------------------------------|---------------------------------------------------------|
| Transfer Learning (CNN)      | `models/train_model.py` — MobileNetV2 base + custom head|
| Image preprocessing          | `waste_classifier.py::_predict_cnn`                     |
| Data augmentation             | `train_model.py` (flip, rotation, zoom, contrast)       |
| Fine-tuning                   | `train_model.py::fine_tune`                              |
| IoT sensor data simulation    | `utils/sensor_simulator.py`                              |
| Optimization (heuristic TSP)  | `utils/route_optimizer.py` (nearest-neighbour + haversine)|
| REST API / Web architecture   | `app.py` (Flask routes)                                  |
| Database design                | `database/models.py` (SQLAlchemy ORM, SQLite)            |
| Frontend visualization          | `templates/dashboard.html`, `static/js/dashboard.js`, Leaflet.js |

## 7. Possible extensions

- Replace the nearest-neighbour heuristic with Google OR-Tools VRP solver for multi-truck routing.
- Deploy on a Raspberry Pi + real ultrasonic sensor (HC-SR04) publishing over MQTT.
- Add user authentication for municipal staff.
- Add SMS/email alerts when a bin crosses the critical threshold (e.g. via Twilio).
- Swap SQLite for PostgreSQL for production deployment.

---
**Note:** This project ships with an offline-friendly fallback classifier so
the complete system (dashboard, sensors, routing, DB) is demonstrable
immediately. Train the CNN with your own dataset (Section 4) for real
AI-grade classification accuracy in your final report/demo.
