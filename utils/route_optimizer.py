"""
Route Optimizer
------------------
Given a depot (truck starting point) and a list of bins that need
collection (fill_level >= threshold), compute an efficient visiting
order using the Nearest Neighbour heuristic on real-world (haversine)
distances. This gives a good, fast approximate solution to the
Travelling Salesman Problem — suitable for real-time route suggestions.

For larger fleets / bin counts, this module can be swapped for a more
advanced solver (e.g. Google OR-Tools VRP) without changing the API
contract of `optimize_route()`.
"""

import math


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance between two lat/lon points, in kilometers."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def optimize_route(depot_lat, depot_lng, bins):
    """
    bins: list of Bin model instances (must have .id, .name, .latitude,
          .longitude, .fill_level)
    Returns: ordered list of dicts describing the visiting sequence,
             each with cumulative distance from the depot.
    """
    if not bins:
        return []

    remaining = [
        {
            "id": b.id,
            "name": b.name,
            "location": b.location,
            "latitude": b.latitude,
            "longitude": b.longitude,
            "fill_level": b.fill_level,
        }
        for b in bins
    ]

    route = []
    current_lat, current_lng = depot_lat, depot_lng
    cumulative_km = 0.0

    while remaining:
        # find nearest unvisited bin to current position
        nearest_idx = min(
            range(len(remaining)),
            key=lambda i: haversine_km(current_lat, current_lng, remaining[i]["latitude"], remaining[i]["longitude"]),
        )
        nearest = remaining.pop(nearest_idx)
        leg_distance = haversine_km(current_lat, current_lng, nearest["latitude"], nearest["longitude"])
        cumulative_km += leg_distance

        nearest["leg_distance_km"] = round(leg_distance, 3)
        nearest["cumulative_distance_km"] = round(cumulative_km, 3)
        nearest["stop_number"] = len(route) + 1

        route.append(nearest)
        current_lat, current_lng = nearest["latitude"], nearest["longitude"]

    return route
