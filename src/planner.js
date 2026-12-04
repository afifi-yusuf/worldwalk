// The trip planner: choose a start and a destination, see the route the graph
// offers, take off. Cities can be picked from the list here or by clicking
// them on the globe (map.js calls pick()).

import { distanceKm } from './geo.js';
import { localTime, zoneOffset } from './journey.js';

const $ = (id) => document.getElementById(id);

export function initPlanner({ graph, planner, thumb, onPreview, onSelection, onStart }) {
  const { cities, nodes } = graph;
  const el = {
    from: $('fromSlot'),
    to: $('toSlot'),
    swap: $('swap'),
    list: $('cities'),
    summary: $('summary'),
    takeoff: $('takeoff'),
    surprise: $('surprise'),
  };
  const reroute = document.createElement('button');
  reroute.type = 'button';
  reroute.id = 'reroute';
  reroute.textContent = 'Another route';
  reroute.hidden = true;
  el.surprise.before(reroute);

  let from = null;
  let to = null;
  let active = 'from'; // which slot the next pick fills
  let startNode; // set when carrying on from a panorama you are standing in
  let trip = null;

  // ---- city list ----
  const order = cities.map((_, i) => i).sort((a, b) => cities[a].name.localeCompare(cities[b].name));
  const buttons = new Map();
  for (const i of order) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'cityChip';
    const img = document.createElement('img');
    img.alt = '';
    img.loading = 'lazy';
    img.src = thumb(cities[i].hero);
    const name = document.createElement('span');
    name.textContent = cities[i].name;
    button.append(img, name);
    button.addEventListener('click', () => pick(i));
    el.list.append(button);
    buttons.set(i, button);
  }

  const km = (value) => `${Math.round(value).toLocaleString()} km`;
  function hoursApart(a, b) {
    const x = zoneOffset(cities[a].tz);
    const y = zoneOffset(cities[b].tz);
    if (x === null || y === null) return '';
    const hours = (y - x) / 60;
    if (hours === 0) return `${cities[b].name} keeps the same time.`;
    const text = Number.isInteger(hours) ? Math.abs(hours) : Math.abs(hours).toFixed(1);
    return `${cities[b].name} is ${text} h ${hours > 0 ? 'ahead' : 'behind'}.`;
  }

  function fillSlot(slot, city, isActive) {
    slot.setAttribute('aria-pressed', String(isActive));
    slot.querySelector('.city').textContent = city === null ? 'Pick a city' : cities[city].name;
    slot.querySelector('.time').textContent = city === null ? '' : `${localTime(cities[city].tz)} now`;
    slot.classList.toggle('empty', city === null);
  }

  function update(vary = 0) {
    fillSlot(el.from, from, active === 'from');
    fillSlot(el.to, to, active === 'to');
    for (const [i, button] of buttons) {
      button.classList.toggle('from', i === from);
      button.classList.toggle('to', i === to);
    }
    trip = from !== null && to !== null ? planner.plan(from, to, { start: startNode, vary }) : null;
    if (trip) {
      const between = trip.cities.slice(1, -1).map((c) => cities[c].name);
      el.summary.textContent =
        `${trip.stops.length} stops, ${km(trip.km)}` +
        (between.length ? `, by way of ${between.join(', ')}. ` : '. ') +
        hoursApart(from, to);
    } else if (from !== null && to !== null) {
      el.summary.textContent = `No chain of matching streets joins ${cities[from].name} and ${cities[to].name} yet. Try another pair.`;
    } else {
      el.summary.textContent = from === null ? 'Choose where to start.' : 'Now choose where to end up.';
    }
    el.takeoff.disabled = !trip;
    reroute.hidden = !trip;
    onSelection(from, to);
    onPreview(trip, from);
  }

  function pick(city) {
    if (active === 'from' && startNode === undefined) {
      from = city;
      if (to === city) to = null;
      active = 'to';
    } else {
      if (city === from) return;
      to = city;
      active = 'to';
    }
    update();
  }

  el.from.addEventListener('click', () => {
    if (startNode !== undefined) return; // the start is where you are standing
    active = 'from';
    update();
  });
  el.to.addEventListener('click', () => {
    active = 'to';
    update();
  });
  el.swap.addEventListener('click', () => {
    if (startNode !== undefined) return;
    [from, to] = [to, from];
    update();
  });
  reroute.addEventListener('click', () => update(0.9));
  el.surprise.addEventListener('click', () => {
    if (startNode === undefined) from = Math.floor(Math.random() * cities.length);
    // Somewhere properly far away, so the trip has room to wander.
    const far = cities.map((_, i) => i).filter((i) => i !== from && distanceKm(cities[from], cities[i]) > 3000);
    const pool = far.length ? far : cities.map((_, i) => i).filter((i) => i !== from);
    to = pool[Math.floor(Math.random() * pool.length)];
    active = 'to';
    update(0.6);
  });
  el.takeoff.addEventListener('click', () => trip && onStart(trip));

  update();

  return {
    pick,
    // Start over, or carry on from a panorama (its city becomes a fixed start).
    reset(options = {}) {
      startNode = options.startNode;
      from = options.fromCity ?? null;
      to = null;
      active = from === null ? 'from' : 'to';
      el.from.disabled = el.swap.disabled = startNode !== undefined;
      update();
    },
    // Plan again with whatever is chosen (the seams on offer have changed).
    refresh: () => update(),
    mapReady(ready) {
      document.body.classList.toggle('hasGlobe', ready);
    },
    node: (i) => nodes[i],
  };
}
