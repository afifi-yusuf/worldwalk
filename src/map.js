// Mapbox globe. It needs two things the repo does not ship with:
//   - an access token in secrets.env as VITE_MAPBOX_TOKEN
//   - panorama positions (see scripts/prepare-data.mjs)
// Without either, the panel says what is missing and the viewer runs as usual.

const token = import.meta.env.VITE_MAPBOX_TOKEN;
const RAD = Math.PI / 180;

// Points along the great circle from a to b ([lon, lat]), so a jump between
// cities draws as an arc over the globe instead of a straight map line.
function greatCircle(a, b, steps = 48) {
  const toVec = ([lon, lat]) => [
    Math.cos(lat * RAD) * Math.cos(lon * RAD),
    Math.cos(lat * RAD) * Math.sin(lon * RAD),
    Math.sin(lat * RAD),
  ];
  const va = toVec(a);
  const vb = toVec(b);
  const angle = Math.acos(Math.min(1, Math.max(-1, va[0] * vb[0] + va[1] * vb[1] + va[2] * vb[2])));
  if (angle < 1e-6) return [a, b];
  const points = [];
  let previousLon = a[0];
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const wa = Math.sin((1 - t) * angle) / Math.sin(angle);
    const wb = Math.sin(t * angle) / Math.sin(angle);
    const v = [0, 1, 2].map((k) => wa * va[k] + wb * vb[k]);
    let lon = Math.atan2(v[1], v[0]) / RAD;
    // Keep longitudes continuous across the antimeridian.
    while (lon - previousLon > 180) lon -= 360;
    while (lon - previousLon < -180) lon += 360;
    previousLon = lon;
    points.push([lon, Math.asin(v[2]) / RAD]);
  }
  return points;
}

export async function initMap(panos, onSelect) {
  const container = document.getElementById('map');
  const message = document.getElementById('mapMessage');
  const located = panos.filter((p) => Number.isFinite(p.lat) && Number.isFinite(p.lon));

  const missing = [];
  if (!token) missing.push('a Mapbox token: add <code>VITE_MAPBOX_TOKEN=…</code> to <code>secrets.env</code>');
  if (!located.length)
    missing.push(
      'panorama positions: add <code>positions.csv</code> (panorama_id,lat,lon,heading) to the dataset and rerun <code>npm run prepare-data</code>'
    );
  if (missing.length) {
    message.innerHTML = `Map is off. Missing:<ul>${missing.map((m) => `<li>${m}</li>`).join('')}</ul>`;
    return null;
  }

  const [{ default: mapboxgl }] = await Promise.all([
    import('mapbox-gl'),
    import('mapbox-gl/dist/mapbox-gl.css'),
  ]);
  mapboxgl.accessToken = token;
  message.remove(); // Mapbox wants an empty container

  const map = new mapboxgl.Map({
    container,
    style: 'mapbox://styles/mapbox/dark-v11',
    projection: 'globe',
    center: [located[0].lon, located[0].lat],
    zoom: 0.6,
    attributionControl: false,
  });
  map.addControl(new mapboxgl.AttributionControl({ compact: true }));

  await new Promise((resolve) => map.on('load', resolve));

  map.setFog({
    color: 'rgb(40, 70, 120)',
    'high-color': 'rgb(30, 90, 200)',
    'horizon-blend': 0.08,
    'space-color': 'rgb(4, 6, 14)',
    'star-intensity': 0.7,
  });

  map.addSource('trail', { type: 'geojson', data: { type: 'FeatureCollection', features: [] } });
  map.addLayer({
    id: 'trail-glow',
    type: 'line',
    source: 'trail',
    layout: { 'line-cap': 'round', 'line-join': 'round' },
    paint: { 'line-color': '#ffcc33', 'line-width': 6, 'line-opacity': 0.25, 'line-blur': 4 },
  });
  map.addLayer({
    id: 'trail',
    type: 'line',
    source: 'trail',
    layout: { 'line-cap': 'round', 'line-join': 'round' },
    paint: { 'line-color': '#ffcc33', 'line-width': 1.5 },
  });

  map.addSource('panos', {
    type: 'geojson',
    data: {
      type: 'FeatureCollection',
      features: located.map((p) => ({
        type: 'Feature',
        properties: { id: p.id },
        geometry: { type: 'Point', coordinates: [p.lon, p.lat] },
      })),
    },
  });
  map.addLayer({
    id: 'panos-glow',
    type: 'circle',
    source: 'panos',
    paint: { 'circle-radius': 9, 'circle-color': '#5aa0ff', 'circle-opacity': 0.25, 'circle-blur': 1 },
  });
  map.addLayer({
    id: 'panos',
    type: 'circle',
    source: 'panos',
    paint: { 'circle-radius': 3, 'circle-color': '#bcd6ff' },
  });
  map.on('click', 'panos', (e) => {
    const pano = panos.find((p) => p.id === e.features[0].properties.id);
    if (pano) onSelect(pano);
  });
  map.on('mouseenter', 'panos', () => (map.getCanvas().style.cursor = 'pointer'));
  map.on('mouseleave', 'panos', () => (map.getCanvas().style.cursor = ''));

  if (located.some((p) => p.placeholder)) {
    const note = document.createElement('div');
    note.className = 'mapNote';
    note.textContent = 'Placeholder positions';
    container.appendChild(note);
  }

  // Arrow showing where the viewer is and which way it is looking.
  const arrow = document.createElement('div');
  arrow.style.cssText =
    'width:0;height:0;border-left:6px solid transparent;border-right:6px solid transparent;border-bottom:16px solid #ffcc33;';
  const marker = new mapboxgl.Marker({ element: arrow, rotationAlignment: 'map' });

  const trail = [];
  let current = null;
  return {
    update(pano, viewHeadingDeg) {
      if (!Number.isFinite(pano.lat)) {
        marker.remove();
        current = null;
        return;
      }
      marker.setRotation((pano.heading ?? 0) + viewHeadingDeg);
      if (pano.id === current?.id) return;

      const here = [pano.lon, pano.lat];
      if (current) {
        trail.push({
          type: 'Feature',
          properties: {},
          geometry: { type: 'LineString', coordinates: greatCircle([current.lon, current.lat], here) },
        });
        if (trail.length > 40) trail.shift();
        map.getSource('trail').setData({ type: 'FeatureCollection', features: trail });
      }
      current = pano;
      marker.setLngLat(here).addTo(map);
      map.flyTo({ center: here, duration: 1500, essential: true });
    },
  };
}
