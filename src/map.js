// Two Mapbox views that follow the journey. They need two things the repo does
// not ship with:
//   - an access token in secrets.env as VITE_MAPBOX_TOKEN
//   - panorama positions (see scripts/prepare-data.mjs)
// Without either, the panel says what is missing and the viewer runs as usual.
//
// Neither map has controls of its own; the viewer drives both cameras.
//   Globe: the whole Earth from space, turned so the current position faces
//          you, with the legs flown so far and the leg in progress.
//   City:  low over the current spot in 3D, turned the way you are looking.
//          As a seam crosses the view it lifts off, follows the great circle
//          to the next place and comes back down, in step with your turning.

import { alongGreatCircle, distanceKm, greatCircle, located } from './geo.js';

const token = import.meta.env.VITE_MAPBOX_TOKEN;
const params = new URLSearchParams(location.search);
const CITY_ZOOM = 15.6;
const CITY_PITCH = 64;
const BRASS = '#ffcc33';

const lerp = (a, b, t) => a + (b - a) * t;
const lerpAngle = (a, b, t) => a + ((((b - a) % 360) + 540) % 360 - 180) * t;
const lineFeature = (coordinates) => ({ type: 'Feature', properties: {}, geometry: { type: 'LineString', coordinates } });
const collection = (features) => ({ type: 'FeatureCollection', features });

export async function initMap(panos) {
  const cityContainer = document.getElementById('map');
  const globeContainer = document.getElementById('globe');
  const message = document.getElementById('mapMessage');
  const placed = panos.filter(located);

  const missing = [];
  if (!token) missing.push('a Mapbox token: add <code>VITE_MAPBOX_TOKEN=…</code> to <code>secrets.env</code>');
  if (!placed.length)
    missing.push(
      'panorama positions: add <code>positions.csv</code> (panorama_id,lat,lon,heading) to the dataset and rerun <code>npm run prepare-data</code>'
    );
  if (missing.length) {
    globeContainer.hidden = true;
    message.innerHTML = `Map is off. Missing:<ul>${missing.map((m) => `<li>${m}</li>`).join('')}</ul>`;
    return null;
  }

  const [{ default: mapboxgl }] = await Promise.all([
    import('mapbox-gl'),
    import('mapbox-gl/dist/mapbox-gl.css'),
  ]);
  mapboxgl.accessToken = token;
  message.remove(); // Mapbox wants an empty container

  const start = [placed[0].lon, placed[0].lat];
  const create = (container, style, zoom) => {
    const map = new mapboxgl.Map({
      container,
      style,
      projection: 'globe',
      center: start,
      zoom,
      interactive: false,
      attributionControl: false,
      fadeDuration: 0,
    });
    map.addControl(new mapboxgl.AttributionControl({ compact: true }));
    return new Promise((resolve) => map.on('style.load', () => resolve(map)));
  };

  // The globe is sized so the whole Earth fits its panel.
  const globeZoom = () => Math.log2((0.8 * globeContainer.clientWidth * Math.PI) / 512);
  const [globe, city] = await Promise.all([
    create(globeContainer, 'mapbox://styles/mapbox/satellite-v9', globeZoom()),
    create(cityContainer, 'mapbox://styles/mapbox/standard', CITY_ZOOM),
  ]);

  globe.setFog({
    color: 'rgb(18, 28, 60)',
    'high-color': 'rgb(40, 110, 230)',
    'horizon-blend': 0.07,
    'space-color': 'rgb(2, 3, 8)',
    'star-intensity': 0.85,
  });

  // City: dusk lighting (warm-lit 3D buildings over blue streets) and no label
  // clutter in a small panel. ?mapLight=night|dawn|day and
  // ?mapTheme=monochrome|faded in the URL try the other looks.
  for (const [property, value] of [
    ['lightPreset', params.get('mapLight') ?? 'dusk'],
    ['theme', params.get('mapTheme') ?? 'default'],
    ['showPointOfInterestLabels', false],
    ['showTransitLabels', false],
    ['showRoadLabels', false],
    ['showPlaceLabels', false],
  ]) {
    try {
      city.setConfigProperty('basemap', property, value);
    } catch {
      // Older styles ignore options they do not know.
    }
  }

  const points = collection(
    placed.map((p) => ({ type: 'Feature', properties: {}, geometry: { type: 'Point', coordinates: [p.lon, p.lat] } }))
  );
  const addRouteLayers = (map, slot, dotRadius) => {
    const top = slot ? { slot } : {};
    map.addSource('trail', { type: 'geojson', data: collection([]) });
    map.addSource('leg', { type: 'geojson', data: collection([]) });
    map.addSource('panos', { type: 'geojson', data: points });
    const round = { 'line-cap': 'round', 'line-join': 'round' };
    map.addLayer({ id: 'trail-glow', type: 'line', source: 'trail', layout: round, ...top,
      paint: { 'line-color': BRASS, 'line-width': 7, 'line-opacity': 0.3, 'line-blur': 5, 'line-emissive-strength': 1 } });
    map.addLayer({ id: 'trail', type: 'line', source: 'trail', layout: round, ...top,
      paint: { 'line-color': BRASS, 'line-width': 1.8, 'line-emissive-strength': 1 } });
    map.addLayer({ id: 'leg', type: 'line', source: 'leg', layout: round, ...top,
      paint: { 'line-color': '#ffffff', 'line-width': 1.6, 'line-dasharray': [1, 2.2], 'line-emissive-strength': 1 } });
    map.addLayer({ id: 'panos', type: 'circle', source: 'panos', ...top,
      paint: { 'circle-radius': dotRadius, 'circle-color': '#9fd0ff', 'circle-opacity': 0.9, 'circle-emissive-strength': 1 } });
  };
  addRouteLayers(globe, null, 1.6);
  addRouteLayers(city, 'top', ['interpolate', ['linear'], ['zoom'], 2, 2, 15, 6]);

  // "You are here" marks, fixed at the middle of each panel.
  const pulse = document.createElement('div');
  pulse.className = 'globeMe';
  const leg = document.createElement('div');
  leg.className = 'mapCaption';
  globeContainer.append(pulse, leg);
  const me = document.createElement('div');
  me.className = 'mapMe';
  const place = document.createElement('div');
  place.className = 'mapCaption';
  cityContainer.append(me, place);

  new ResizeObserver(() => (lastCamera = '')).observe(globeContainer);

  const trail = [];
  let arrived = null; // last place the journey settled in
  let legKey = '';
  let lastCamera = '';

  return {
    // from / to: the panoramas either side of the nearest seam. t: how far the
    // view has crossed it (0 = still at `from`, 1 = arrived at `to`).
    update({ from, to, t, bearingFrom, bearingTo }) {
      const a = located(from) ? from : located(to) ? to : null;
      const b = located(to) ? to : a;
      if (!a) return;

      const flying = a !== b && t > 0 && t < 1;
      const km = a === b ? 0 : distanceKm(a, b);
      const center = a === b ? [a.lon, a.lat] : alongGreatCircle([a.lon, a.lat], [b.lon, b.lat], t);
      // The farther apart the two places, the higher the city view climbs.
      const cruise = Math.min(CITY_ZOOM, 14.5 - Math.log2(Math.max(km, 1)));
      const lift = flying ? Math.sin(Math.PI * t) ** 0.6 : 0;
      const zoom = lerp(CITY_ZOOM, cruise, lift);
      const bearing = lerpAngle(located(from) ? bearingFrom : bearingTo, located(to) ? bearingTo : bearingFrom, t);

      const key = `${center[0].toFixed(5)},${center[1].toFixed(5)},${zoom.toFixed(2)},${bearing.toFixed(1)}`;
      if (key !== lastCamera) {
        city.jumpTo({ center, zoom, pitch: CITY_PITCH * (1 - lift), bearing });
        globe.jumpTo({ center, zoom: globeZoom(), pitch: 0, bearing: 0 });
        lastCamera = key;
      }
      globeContainer.classList.toggle('flying', flying);
      cityContainer.classList.toggle('flying', flying);

      // The leg in progress, drawn ahead of you on both maps.
      const nextLegKey = flying ? `${a.id}>${b.id}` : '';
      if (nextLegKey !== legKey) {
        legKey = nextLegKey;
        const data = collection(flying ? [lineFeature(greatCircle([a.lon, a.lat], [b.lon, b.lat]))] : []);
        globe.getSource('leg').setData(data);
        city.getSource('leg').setData(data);
      }
      const legText = flying ? `${a.place ?? '…'} → ${b.place ?? '…'} · ${Math.round(km).toLocaleString()} km` : '';
      if (leg.textContent !== legText) leg.textContent = legText;
      const placeText = (t < 0.5 ? a : b).place ?? '';
      if (place.textContent !== placeText) place.textContent = placeText;

      const settled = t >= 1 ? b : t <= 0 ? a : null;
      if (settled && settled !== arrived) {
        if (arrived) {
          trail.push(lineFeature(greatCircle([arrived.lon, arrived.lat], [settled.lon, settled.lat])));
          if (trail.length > 80) trail.shift();
          globe.getSource('trail').setData(collection(trail));
          city.getSource('trail').setData(collection(trail));
        }
        arrived = settled;
      }
    },
  };
}
