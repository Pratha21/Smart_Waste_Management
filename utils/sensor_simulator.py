"""
IoT Sensor Simulator
----------------------
Simulates ultrasonic distance sensors mounted at the top of each waste
bin. In a real deployment this would be replaced by actual sensor
readings (e.g. HC-SR04 ultrasonic sensor + ESP32/Arduino publishing to
this Flask app's /api/bins/<id>/simulate style endpoint, or over
MQTT -> a small bridge script that calls the REST API).

Fill level is expressed as a percentage (0 = empty, 100 = full).
"""

import random
from datetime import datetime


def _next_fill_level(current_level, capacity_liters):
    """
    Model realistic bin filling behaviour:
    - Bins mostly trend upward (waste accumulates).
    - Small chance of a reset to near-0 (bin was just emptied by a truck).
    - Fill rate scaled slightly by capacity (smaller bins fill faster
      relative to their size in high-traffic areas).
    """
    # 4% chance the bin was just emptied
    if random.random() < 0.04:
        return random.randint(0, 5)

    base_increment = random.uniform(1.5, 6.0)
    capacity_factor = 240.0 / max(capacity_liters, 1)
    increment = base_increment * capacity_factor

    new_level = current_level + increment
    new_level += random.uniform(-1.0, 1.0)  # sensor noise
    return max(0, min(100, round(new_level)))


def simulate_single_bin(bin_obj):
    bin_obj.fill_level = _next_fill_level(bin_obj.fill_level, bin_obj.capacity_liters)
    bin_obj.last_updated = datetime.utcnow()
    return bin_obj


def simulate_all_bins(bins):
    for b in bins:
        simulate_single_bin(b)
    return bins
