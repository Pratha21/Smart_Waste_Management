"""
Database models for Smart Waste Management System
"""

from datetime import datetime
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


class Bin(db.Model):
    __tablename__ = "bins"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(80), nullable=False)
    location = db.Column(db.String(150))
    latitude = db.Column(db.Float, nullable=False)
    longitude = db.Column(db.Float, nullable=False)
    capacity_liters = db.Column(db.Integer, default=240)
    fill_level = db.Column(db.Integer, default=0)  # percentage 0-100
    last_updated = db.Column(db.DateTime, default=datetime.utcnow)

    def status(self):
        if self.fill_level >= 80:
            return "critical"
        elif self.fill_level >= 50:
            return "warning"
        return "ok"

    def to_dict(self):
        return {
            "id": self.id,
            "name": self.name,
            "location": self.location,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "capacity_liters": self.capacity_liters,
            "fill_level": self.fill_level,
            "status": self.status(),
            "last_updated": self.last_updated.isoformat() if self.last_updated else None,
        }


class CollectionLog(db.Model):
    __tablename__ = "collection_logs"

    id = db.Column(db.Integer, primary_key=True)
    route_bin_ids = db.Column(db.String(300))  # comma separated bin ids
    num_bins = db.Column(db.Integer)
    threshold_used = db.Column(db.Integer)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class ClassificationLog(db.Model):
    __tablename__ = "classification_logs"

    id = db.Column(db.Integer, primary_key=True)
    image_path = db.Column(db.String(300))
    predicted_label = db.Column(db.String(50))
    confidence = db.Column(db.Float)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
