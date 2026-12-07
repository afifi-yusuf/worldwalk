// Plans a journey on the seam graph, in the browser, the moment a start and a
// destination are chosen.
//
// The graph (public/graph.json, built by scripts/build-graph.mjs) holds, for
// every panorama, its best seam to each other city. A journey is a chain of
// those seams from any panorama in the start city to any in the destination.
//
// The one-seam route is never the interesting one, so the planner asks for a
// number of hops that grows with the distance, then finds the cheapest chain
// with exactly that many, where a chain pays for:
//   - each seam's own cost (how visibly the two panoramas differ at the join);
//   - dull stops (low appeal);
//   - wandering: distance flown beyond the direct line;
//   - waiting: how far you must turn inside a stop before its next seam.
// The last one depends on the seam you came in by and the one you leave by,
// so the search runs over seams (edges), not panoramas.

import { distanceKm } from './geo.js';

export const MIN_DWELL = 180; // degrees turned inside a stop before the next seam; keeps two seams off screen at once
const KM_PER_HOP = 2000;
const MAX_HOPS = 7;
const DULL = 0.06; // cost of a stop with no appeal at all
const PLAIN = 0.012; // cost of a stop that is not beside a landmark
const WANDER = 0.2; // cost of flying one whole extra direct-distance
const WAIT = 0.03; // cost of a full extra turn inside one stop

const mod = (n, m) => ((n % m) + m) % m;

export function createPlanner(graph) {
  const { nodes, cities, edgeStart, edgeTo, edgeExit, edgeEntry } = graph;
  const E = edgeTo.length;
  const cost = Float32Array.from(graph.edgeCost, (c) => c / 10000);
  const edgeFrom = new Int32Array(E);
  for (let a = 0; a < nodes.length; a++) for (let e = edgeStart[a]; e < edgeStart[a + 1]; e++) edgeFrom[e] = a;

  // Seams arriving at each panorama.
  const inStart = new Int32Array(nodes.length + 1);
  for (let e = 0; e < E; e++) inStart[edgeTo[e] + 1]++;
  for (let b = 0; b < nodes.length; b++) inStart[b + 1] += inStart[b];
  const inEdges = new Int32Array(E);
  const fill = inStart.slice(0, nodes.length);
  for (let e = 0; e < E; e++) inEdges[fill[edgeTo[e]]++] = e;

  const cityKm = cities.map((a) => cities.map((b) => distanceKm(a, b)));
  const dwell = (e, f) => MIN_DWELL + mod(edgeExit[f] - edgeEntry[e] - MIN_DWELL, 360);

  // from, to: city indices. options.start: a panorama to start from (when
  // carrying on from where you are); options.vary: 0..1, how much to shake the
  // costs so that asking again gives a different route.
  function plan(from, to, options = {}) {
    if (from === to) return null;
    const direct = cityKm[from][to];
    const wanted = Math.max(2, Math.min(MAX_HOPS, Math.round(direct / KM_PER_HOP) + 2));
    const shake = options.vary ? Float32Array.from({ length: E }, () => 1 + options.vary * (Math.random() - 0.5)) : null;
    const w = (e) => (shake ? cost[e] * shake[e] : cost[e]);
    const scale = Math.max(direct, 1000);
    const wander = (b, c) => (WANDER * (cityKm[b][c] + cityKm[c][to] - cityKm[b][to])) / scale;
    // The ordinary experiment deliberately removes aesthetic and landmark
    // preferences so route choice measures seam compatibility alone.
    const dull = graph.selectionMode === 'ordinary'
      ? () => 0
      : (i) => DULL * (1 - nodes[i].appeal) + (nodes[i].landmarkMetres <= 320 ? 0 : PLAIN);

    // The wanted length first, then shorter ones, then one longer.
    const lengths = [wanted];
    for (let h = wanted - 1; h >= 2; h--) lengths.push(h);
    lengths.push(wanted + 1, 1);
    for (const hops of lengths) {
      let reach = new Float32Array(E).fill(Infinity);
      const back = [];
      // First seam, out of the start city.
      for (let a = 0; a < nodes.length; a++) {
        if (options.start !== undefined ? a !== options.start : nodes[a].city !== from) continue;
        for (let e = edgeStart[a]; e < edgeStart[a + 1]; e++) {
          const c = nodes[edgeTo[e]].city;
          if ((c === to) !== (hops === 1) || c === from) continue;
          reach[e] = 3 * dull(a) + w(e) + wander(from, c); // and set off from somewhere worth seeing
        }
      }
      for (let h = 2; h <= hops; h++) {
        const next = new Float32Array(E).fill(Infinity);
        const via = new Int32Array(E).fill(-1);
        for (let b = 0; b < nodes.length; b++) {
          const cityB = nodes[b].city;
          for (let f = edgeStart[b]; f < edgeStart[b + 1]; f++) {
            const cityC = nodes[edgeTo[f]].city;
            if ((cityC === to) !== (h === hops) || cityC === from) continue;
            let best = Infinity, bestE = -1;
            for (let i = inStart[b]; i < inStart[b + 1]; i++) {
              const e = inEdges[i];
              if (reach[e] === Infinity || nodes[edgeFrom[e]].city === cityC) continue;
              const total = reach[e] + (WAIT * (dwell(e, f) - MIN_DWELL)) / 360;
              if (total < best) (best = total), (bestE = e);
            }
            if (bestE === -1) continue;
            next[f] = best + w(f) + dull(b) + wander(cityB, cityC);
            via[f] = bestE;
          }
        }
        back.push(via);
        reach = next;
      }
      let last = -1;
      for (let e = 0; e < E; e++) {
        if (reach[e] === Infinity) continue;
        const total = reach[e] + 3 * dull(edgeTo[e]); // arrive somewhere worth arriving
        if (last === -1 || total < reach[last] + 3 * dull(edgeTo[last])) last = e;
      }
      if (last === -1) continue;

      const edges = [last];
      for (let h = back.length - 1; h >= 0; h--) edges.unshift(back[h][edges[0]]);
      // A city twice in one trip reads as a mistake; try another length.
      const visited = [nodes[edgeFrom[edges[0]]].city, ...edges.map((e) => nodes[edgeTo[e]].city)];
      if (new Set(visited).size !== visited.length && hops !== 1) continue;

      const stops = edges.map((e) => ({ node: edgeFrom[e], exit: edgeExit[e], entry: edgeEntry[e], cost: cost[e] }));
      stops.push({ node: edgeTo[last] });
      let km = 0;
      for (let i = 1; i < stops.length; i++) km += distanceKm(nodes[stops[i - 1].node], nodes[stops[i].node]);
      return { stops, km, from, to, cities: visited };
    }
    return null;
  }

  return { plan, cityKm };
}

// Minutes a time zone is ahead of UTC right now.
export function zoneOffset(tz, at = new Date()) {
  if (!tz) return null;
  try {
    const wall = (zone) => Date.parse(at.toLocaleString('en-US', { timeZone: zone }));
    return Math.round((wall(tz) - wall('UTC')) / 60000);
  } catch {
    return null;
  }
}

export function localTime(tz, at = new Date()) {
  if (!tz) return '';
  try {
    return new Intl.DateTimeFormat('en-GB', { hour: '2-digit', minute: '2-digit', timeZone: tz }).format(at);
  } catch {
    return '';
  }
}
