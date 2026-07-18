// ---------------------------------------------------------------
// Smart Waste Management - Dashboard client logic
// Handles: Leaflet map, bin markers, sensor simulation, stats,
// and route optimization visualization.
// ---------------------------------------------------------------

let map;
let markers = {};
let routeLine;

function statusColor(status) {
  if (status === "critical") return "#c62828";
  if (status === "warning") return "#ef6c00";
  return "#2e7d32";
}

function initMap(bins) {
  if (bins.length === 0) {
    map = L.map("map").setView([25.3176, 82.9739], 14);
  } else {
    map = L.map("map").setView([bins[0].latitude, bins[0].longitude], 14);
  }
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: "&copy; OpenStreetMap contributors",
    maxZoom: 19,
  }).addTo(map);

  bins.forEach((b) => addOrUpdateMarker(b));
}

function addOrUpdateMarker(bin) {
  const popupHtml = `<strong>${bin.name}</strong><br>${bin.location}<br>Fill: ${bin.fill_level}% (${bin.status})`;
  if (markers[bin.id]) {
    markers[bin.id].setLatLng([bin.latitude, bin.longitude]);
    markers[bin.id].setStyle({ color: statusColor(bin.status), fillColor: statusColor(bin.status) });
    markers[bin.id].setPopupContent(popupHtml);
  } else {
    const marker = L.circleMarker([bin.latitude, bin.longitude], {
      radius: 10,
      color: statusColor(bin.status),
      fillColor: statusColor(bin.status),
      fillOpacity: 0.8,
    }).addTo(map);
    marker.bindPopup(popupHtml);
    markers[bin.id] = marker;
  }
}

function renderBinList(bins) {
  const container = document.getElementById("binList");
  container.innerHTML = "";
  bins.forEach((b) => {
    const div = document.createElement("div");
    div.className = `bin-card status-${b.status}`;
    div.dataset.id = b.id;
    div.innerHTML = `
      <strong>${b.name}</strong> <span class="badge">${b.status}</span>
      <div>${b.location || ""}</div>
      <div class="fill-bar-outer"><div class="fill-bar-inner" style="width:${b.fill_level}%;"></div></div>
      <div class="fill-text">${b.fill_level}% full</div>
    `;
    container.appendChild(div);
  });
}

function refreshStats() {
  fetch("/api/stats")
    .then((r) => r.json())
    .then((s) => {
      document.getElementById("statTotal").innerText = s.total_bins;
      document.getElementById("statCritical").innerText = s.critical_bins;
      document.getElementById("statAvg").innerText = s.average_fill_level + "%";
      document.getElementById("statClassifications").innerText = s.total_classifications;
    });
}

function loadBins() {
  return fetch("/api/bins")
    .then((r) => r.json())
    .then((bins) => {
      if (!map) {
        initMap(bins);
      } else {
        bins.forEach((b) => addOrUpdateMarker(b));
      }
      renderBinList(bins);
      return bins;
    });
}

function simulateSensors() {
  fetch("/api/bins/simulate", { method: "POST" })
    .then((r) => r.json())
    .then((bins) => {
      bins.forEach((b) => addOrUpdateMarker(b));
      renderBinList(bins);
      refreshStats();
    });
}

function optimizeRoute() {
  const threshold = document.getElementById("thresholdInput").value || 70;
  fetch(`/api/route/optimize?threshold=${threshold}&depot_lat=25.3150&depot_lng=82.9755`)
    .then((r) => r.json())
    .then((data) => {
      const panel = document.getElementById("routePanel");
      const list = document.getElementById("routeList");
      list.innerHTML = "";

      if (data.stops.length === 0) {
        panel.style.display = "block";
        list.innerHTML = "<li>No bins currently above threshold. No collection needed.</li>";
        return;
      }

      data.stops.forEach((stop) => {
        const li = document.createElement("li");
        li.innerText = `${stop.name} (${stop.location || "N/A"}) — fill: ${stop.fill_level}% — +${stop.leg_distance_km} km (total ${stop.cumulative_distance_km} km)`;
        list.appendChild(li);
      });
      panel.style.display = "block";

      // draw route line on map
      if (routeLine) map.removeLayer(routeLine);
      const latlngs = [[25.3150, 82.9755], ...data.stops.map((s) => [s.latitude, s.longitude])];
      routeLine = L.polyline(latlngs, { color: "#1565c0", weight: 4, dashArray: "6,6" }).addTo(map);
      map.fitBounds(routeLine.getBounds());
    });
}

document.addEventListener("DOMContentLoaded", () => {
  loadBins().then(refreshStats);
  document.getElementById("simulateBtn").addEventListener("click", simulateSensors);
  document.getElementById("optimizeBtn").addEventListener("click", optimizeRoute);
});
