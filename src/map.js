// Two Mapbox views. They need an access token in secrets.env as
// VITE_MAPBOX_TOKEN; without one the planner falls back to its city list and
// the journey simply has no maps.
//
//   Globe: while planning it is the stage: drag it, click a city to choose it,
//          and the planned route is drawn with a plane running along it. On a
//          journey it shrinks into the corner and turns so that where you are
//          faces you, with the route flown so far and a plane on the leg in
//          progress.
//   City:  low over the current spot in 3D, turned the way you are looking.
//          As a seam crosses the view it lifts off, follows the great circle
//          to the next place and comes back down, in step with your turning.
//          It is only created when the first journey starts.

import { alongGreatCircle, distanceKm, greatCircle, located } from './geo.js';

const token = import.meta.env.VITE_MAPBOX_TOKEN;
const params = new URLSearchParams(location.search);
const CITY_ZOOM = 15.6;
const CITY_PITCH = 64;
const BRASS = '#ffcc33';
const RAD = Math.PI / 180;
const PLANE =
  '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 1.5c.9 0 1.5 1.1 1.5 2.6v5l8 4.9v2.2l-8-2.5v4.6l2.4 1.8V22L12 20.9 8.1 22v-1.9l2.4-1.8v-4.6l-8 2.5V14l8-4.9v-5c0-1.5.6-2.6 1.5-2.6z"/></svg>';

const lerp = (a, b, t) => a + (b - a) * t;
const lerpAngle = (a, b, t) => a + ((((b - a) % 360) + 540) % 360 - 180) * t;
const lineFeature = (coordinates) => ({ type: 'Feature', properties: {}, geometry: { type: 'LineString', coordinates } });
const collection = (features) => ({ type: 'FeatureCollection', features });
const at = (place) => [place.lon, place.lat];

// Compass bearing to leave `from` by to reach `to` ([lon, lat] pairs).
function bearing(from, to) {
  const dLon = (to[0] - from[0]) * RAD;
  const y = Math.sin(dLon) * Math.cos(to[1] * RAD);
  const x = Math.cos(from[1] * RAD) * Math.sin(to[1] * RAD) - Math.sin(from[1] * RAD) * Math.cos(to[1] * RAD) * Math.cos(dLon);
  return Math.atan2(y, x) / RAD;
}

// One line through all the places, following great circles.
function routeLine(places) {
  const points = [];
  for (let i = 1; i < places.length; i++) {
    const leg = greatCircle(at(places[i - 1]), at(places[i]), 40);
    // Keep longitudes continuous from one leg to the next.
    const shift = points.length ? Math.round((points[points.length - 1][0] - leg[0][0]) / 360) * 360 : 0;
    for (const [lon, lat] of points.length ? leg.slice(1) : leg) points.push([lon + shift, lat]);
  }
  return points;
}

export async function initMap(graph, { onPickCity }) {
  const maps = document.getElementById('maps');
  const cityContainer = document.getElementById('map');
  const globeContainer = document.getElementById('globe');
  if (!token) {
    maps.hidden = true;
    if (!import.meta.env.PROD) console.info('Maps are off: add VITE_MAPBOX_TOKEN=… to secrets.env to turn them on.');
    return null;
  }

  const [{ default: mapboxgl }] = await Promise.all([import('mapbox-gl'), import('mapbox-gl/dist/mapbox-gl.css')]);
  mapboxgl.accessToken = token;

  const { cities } = graph;
  let mode = 'plan';
  // The globe is sized so the whole Earth fits its container.
  const globeZoom = (share = 0.8) =>
    Math.log2((share * Math.min(globeContainer.clientWidth, globeContainer.clientHeight || globeContainer.clientWidth) * Math.PI) / 512);

  const globe = new mapboxgl.Map({
    container: globeContainer,
    style: 'mapbox://styles/mapbox/satellite-v9',
    projection: 'globe',
    center: [8, 28],
    zoom: globeZoom(0.86),
    attributionControl: false,
    fadeDuration: 0,
    dragRotate: false,
    pitchWithRotate: false,
    touchPitch: false,
    maxZoom: 5,
    minZoom: 0.4,
  });
  globe.addControl(new mapboxgl.AttributionControl({ compact: true }));
  globe.touchZoomRotate.disableRotation();
  await new Promise((resolve) => globe.on('style.load', resolve));

  globe.setFog({
    color: 'rgb(18, 28, 60)',
    'high-color': 'rgb(40, 110, 230)',
    'horizon-blend': 0.07,
    'space-color': 'rgb(2, 3, 8)',
    'star-intensity': 0.85,
  });

  const round = { 'line-cap': 'round', 'line-join': 'round' };
  function addRouteLayers(target, slot) {
    const top = slot ? { slot } : {};
    for (const id of ['plan', 'trail', 'leg', 'stops']) target.addSource(id, { type: 'geojson', data: collection([]) });
    target.addLayer({ id: 'plan', type: 'line', source: 'plan', layout: round, ...top,
      paint: { 'line-color': '#ffffff', 'line-width': 1.4, 'line-opacity': 0.75, 'line-dasharray': [1, 2.2], 'line-emissive-strength': 1 } });
    target.addLayer({ id: 'trail-glow', type: 'line', source: 'trail', layout: round, ...top,
      paint: { 'line-color': BRASS, 'line-width': 7, 'line-opacity': 0.3, 'line-blur': 5, 'line-emissive-strength': 1 } });
    target.addLayer({ id: 'trail', type: 'line', source: 'trail', layout: round, ...top,
      paint: { 'line-color': BRASS, 'line-width': 2, 'line-emissive-strength': 1 } });
    target.addLayer({ id: 'stops', type: 'circle', source: 'stops', ...top,
      paint: { 'circle-radius': 3, 'circle-color': '#ffffff', 'circle-stroke-color': BRASS, 'circle-stroke-width': 1.5, 'circle-emissive-strength': 1 } });
  }
  addRouteLayers(globe, null);

  // ---- city markers, for picking ----
  const markers = cities.map((city, i) => {
    const element = document.createElement('button');
    element.type = 'button';
    element.className = 'cityDot';
    element.setAttribute('aria-label', city.name);
    // Mapbox moves the button with a transform, so the dot that grows on
    // hover has to be a child: scaling the button itself would shift it.
    const label = document.createElement('span');
    label.textContent = city.name;
    element.append(document.createElement('i'), label);
    element.addEventListener('click', (event) => {
      event.stopPropagation();
      onPickCity(i);
    });
    new mapboxgl.Marker({ element, occludedOpacity: 0 }).setLngLat(at(city)).addTo(globe);
    return element;
  });

  // A plane that runs along the planned route while you look at it.
  const previewPlane = document.createElement('div');
  previewPlane.className = 'plane preview';
  previewPlane.innerHTML = PLANE;
  const previewMarker = new mapboxgl.Marker({ element: previewPlane, occludedOpacity: 0, rotationAlignment: 'map' });
  let planLine = null;
  let planStarted = 0;

  // The globe turns slowly until someone takes hold of it.
  let spinning = !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  for (const event of ['mousedown', 'touchstart', 'wheel']) globe.on(event, () => (spinning = false));
  let lastTick = performance.now();
  function tick(now) {
    const dt = Math.min(now - lastTick, 100) / 1000;
    lastTick = now;
    if (mode === 'plan') {
      // Markers on the far side of the globe are hidden.
      const centre = globe.getCenter();
      const facing = { lat: centre.lat, lon: centre.lng };
      markers.forEach((marker, i) => marker.classList.toggle('behind', distanceKm(facing, cities[i]) > 8600));
      if (spinning && !globe.isMoving()) {
        globe.jumpTo({ center: [centre.lng + 5 * dt, centre.lat] });
      }
      if (planLine) {
        const lap = 3500 + planLine.length * 28;
        // A frame's timestamp can be slightly earlier than the moment the plan was set.
        const along = ((Math.max(0, now - planStarted) % lap) / lap) * (planLine.length - 1);
        const i = Math.min(Math.floor(along), planLine.length - 2);
        const f = along - i;
        const here = [lerp(planLine[i][0], planLine[i + 1][0], f), lerp(planLine[i][1], planLine[i + 1][1], f)];
        previewMarker.setLngLat(here).setRotation(bearing(planLine[i], planLine[i + 1]));
      }
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);

  // ---- journey furniture ----
  const plane = document.createElement('div');
  plane.className = 'plane me';
  plane.innerHTML = PLANE;
  const pulse = document.createElement('div');
  pulse.className = 'globeMe';
  const leg = document.createElement('div');
  leg.className = 'mapCaption';
  globeContainer.append(pulse, plane, leg);
  const me = document.createElement('div');
  me.className = 'mapMe';
  const place = document.createElement('div');
  place.className = 'mapCaption';
  cityContainer.append(me, place);

  let city = null; // the low 3D map, made when the first journey starts
  let cityLoading = null;
  function ensureCity() {
    if (cityLoading) return cityLoading;
    cityLoading = new Promise((resolve) => {
      const created = new mapboxgl.Map({
        container: cityContainer,
        style: 'mapbox://styles/mapbox/standard',
        projection: 'globe',
        center: at(stops[0] ?? cities[0]),
        zoom: CITY_ZOOM,
        interactive: false,
        attributionControl: false,
        fadeDuration: 0,
      });
      created.addControl(new mapboxgl.AttributionControl({ compact: true }));
      created.on('style.load', () => {
        // Dusk lighting (warm-lit 3D buildings over blue streets) and no label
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
            created.setConfigProperty('basemap', property, value);
          } catch {
            // Older styles ignore options they do not know.
          }
        }
        addRouteLayers(created, 'top');
        city = created;
        syncJourney();
        resolve();
      });
    });
    return cityLoading;
  }

  let stops = []; // the journey's places, in order
  let shownStop = -1;
  let shownLeg = '';
  let lastCamera = '';
  new ResizeObserver(() => {
    globe.resize();
    lastCamera = '';
    if (mode === 'plan') frame();
  }).observe(globeContainer);

  const both = (work) => {
    work(globe);
    if (city) work(city);
  };
  function syncJourney() {
    const points = collection(stops.map((stop) => ({ type: 'Feature', properties: {}, geometry: { type: 'Point', coordinates: at(stop) } })));
    both((target) => {
      target.getSource('stops').setData(mode === 'travel' ? points : collection([]));
      target.getSource('plan').setData(stops.length > 1 ? collection([lineFeature(routeLine(stops))]) : collection([]));
    });
    shownStop = -1;
    shownLeg = '';
    lastCamera = '';
  }

  // Planning view: turn the globe to show what has been chosen.
  let selection = [null, null];
  function frame() {
    if (mode !== 'plan') return;
    const [from, to] = selection;
    const zoom = globeZoom(0.86);
    if (from !== null && to !== null) {
      const middle = alongGreatCircle(at(cities[from]), at(cities[to]), 0.5);
      globe.easeTo({ center: middle, zoom, duration: 1400 });
    } else if (from !== null || to !== null) {
      globe.easeTo({ center: at(cities[from ?? to]), zoom, duration: 1200 });
    } else {
      globe.easeTo({ zoom, duration: 600 });
    }
  }

  return {
    setMode(next) {
      mode = next;
      globe.resize();
      const handlers = [globe.dragPan, globe.scrollZoom, globe.doubleClickZoom, globe.touchZoomRotate, globe.keyboard, globe.boxZoom];
      for (const handler of handlers) mode === 'plan' ? handler.enable() : handler.disable();
      if (mode === 'plan') {
        globe.touchZoomRotate.disableRotation();
        stops = [];
        both((target) => target.getSource('trail').setData(collection([])));
        syncJourney();
        frame();
      } else {
        previewMarker.remove();
        planLine = null;
        ensureCity();
      }
    },

    // from, to: city indices or null.
    setSelection(from, to) {
      selection = [from, to];
      markers.forEach((marker, i) => {
        marker.classList.toggle('from', i === from);
        marker.classList.toggle('to', i === to);
      });
      if (from !== null || to !== null) spinning = false;
      frame();
    },

    // The route on offer for the chosen pair (places in order), or null.
    showPlan(places) {
      if (mode !== 'plan') return;
      planLine = places?.length > 1 ? routeLine(places) : null;
      globe.getSource('plan').setData(planLine ? collection([lineFeature(planLine)]) : collection([]));
      globe.getSource('stops').setData(
        collection((places ?? []).map((stop) => ({ type: 'Feature', properties: {}, geometry: { type: 'Point', coordinates: at(stop) } })))
      );
      if (planLine) {
        planStarted = performance.now();
        previewMarker.setLngLat(planLine[0]).addTo(globe);
      } else {
        previewMarker.remove();
      }
    },

    setJourney(places) {
      stops = places;
      syncJourney();
    },

    // from / to: the panoramas either side of the nearest seam. t: how far the
    // view has crossed it (0 = still at `from`, 1 = arrived at `to`). stop:
    // index of the stop under the view centre.
    update({ from, to, t, bearingFrom, bearingTo, stop }) {
      const a = located(from) ? from : located(to) ? to : null;
      const b = located(to) ? to : a;
      if (!a || mode !== 'travel') return;

      const flying = a !== b && t > 0 && t < 1;
      const km = a === b ? 0 : distanceKm(a, b);
      const center = a === b ? at(a) : alongGreatCircle(at(a), at(b), t);
      // The farther apart the two places, the higher the city view climbs.
      const cruise = Math.min(CITY_ZOOM, 14.5 - Math.log2(Math.max(km, 1)));
      const lift = flying ? Math.sin(Math.PI * t) ** 0.6 : 0;
      const zoom = lerp(CITY_ZOOM, cruise, lift);
      const view = lerpAngle(located(from) ? bearingFrom : bearingTo, located(to) ? bearingTo : bearingFrom, t);

      const key = `${center[0].toFixed(5)},${center[1].toFixed(5)},${zoom.toFixed(2)},${view.toFixed(1)}`;
      if (key !== lastCamera) {
        city?.jumpTo({ center, zoom, pitch: CITY_PITCH * (1 - lift), bearing: view });
        globe.jumpTo({ center, zoom: globeZoom(), pitch: 0, bearing: 0 });
        lastCamera = key;
        if (flying) plane.style.transform = `translate(-50%, -50%) rotate(${bearing(center, at(b)).toFixed(1)}deg)`;
      }
      globeContainer.classList.toggle('flying', flying);
      cityContainer.classList.toggle('flying', flying);

      // Flown so far: every finished leg, plus the part of this one behind you.
      const legKey = `${stop}:${flying ? t.toFixed(2) : ''}`;
      if (legKey !== shownLeg || stop !== shownStop) {
        shownLeg = legKey;
        shownStop = stop;
        const done = stops.slice(0, stops.indexOf(a) + 1);
        const flown = done.length > 1 ? routeLine(done) : done.map(at);
        if (flying) flown.push(...greatCircle(at(a), center, 12).slice(1));
        both((target) => target.getSource('trail').setData(flown.length > 1 ? collection([lineFeature(flown)]) : collection([])));
      }

      const legText = flying ? `${graph.cities[a.city].name} → ${graph.cities[b.city].name} · ${Math.round(km).toLocaleString()} km` : '';
      if (leg.textContent !== legText) leg.textContent = legText;
      const here = t < 0.5 ? a : b;
      const placeText = here.landmark && here.landmarkMetres <= 320 ? here.landmark : graph.cities[here.city].name;
      if (place.textContent !== placeText) place.textContent = placeText;
    },
  };
}
