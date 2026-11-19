// Leaflet helpers (Leaflet is vendored under web/vendor; tiles need internet).

import { cityColor } from './ui.js';

export function makeMap(container, { zoomControl = true, attribution = true } = {}) {
  if (!window.L) return null;
  const map = L.map(container, { zoomControl, attributionControl: attribution, worldCopyJump: true, minZoom: 1 })
    .setView([30, 0], 2);
  // Esri's dark grey canvas works without an API key (CARTO now needs one).
  const esri = 'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas';
  L.tileLayer(`${esri}/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}`, {
    attribution: 'Tiles &copy; Esri &mdash; Esri, HERE, Garmin, &copy; OpenStreetMap contributors',
    maxNativeZoom: 16,
    maxZoom: 19,
  }).addTo(map);
  L.tileLayer(`${esri}/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}`, { maxNativeZoom: 16, maxZoom: 19 }).addTo(map);
  return map;
}

export function dot(lat, lon, city, opts = {}) {
  return L.circleMarker([lat, lon], {
    radius: opts.radius || 5,
    color: '#0a0c0f',
    weight: 1,
    fillColor: cityColor(city),
    fillOpacity: 0.9,
    ...opts,
  });
}

// Journey overlay: numbered stops joined in order, current stop highlighted.
export class JourneyOverlay {
  constructor(map) {
    this.map = map;
    this.layer = L.layerGroup().addTo(map);
    this.markers = [];
    this.current = -1;
  }

  set(segments) {
    this.layer.clearLayers();
    this.markers = [];
    this.current = -1;
    const pts = [];
    segments.forEach((s, i) => {
      if (s.lat == null || s.lon == null) { this.markers.push(null); return; }
      pts.push([s.lat, s.lon]);
      const m = dot(s.lat, s.lon, s.city, { radius: 5 }).bindTooltip(`${i + 1}. ${s.city || ''}`, { direction: 'top' });
      m.addTo(this.layer);
      this.markers.push(m);
    });
    if (pts.length > 1) L.polyline(pts, { color: '#ffb454', weight: 1.5, opacity: 0.7, dashArray: '4 4' }).addTo(this.layer);
    if (pts.length) this.map.fitBounds(L.latLngBounds(pts).pad(0.3), { maxZoom: 13 });
  }

  highlight(i) {
    if (i === this.current) return;
    const prev = this.markers[this.current];
    if (prev) prev.setStyle({ radius: 5, weight: 1, color: '#0a0c0f' });
    this.current = i;
    const m = this.markers[i];
    if (m) {
      m.setStyle({ radius: 9, weight: 2, color: '#ffffff' });
      m.bringToFront();
      if (!this.map.getBounds().pad(-0.1).contains(m.getLatLng())) this.map.panTo(m.getLatLng());
    }
  }
}
