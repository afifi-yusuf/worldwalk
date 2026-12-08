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
const QUALITY = 0.01; // small penalty for a technically weaker but still accepted stop
const SCENIC_ENDPOINT = 0.003; // tiny scenic tie-breaker, only where a journey starts or ends
const WANDER = 0.2; // cost of flying one whole extra direct-distance
const WAIT = 0.03; // cost of a full extra turn inside one stop
const NEAR_BEST = 0.05; // randomly choose a route no more than 5% above the cheapest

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
  const previousRoute = new Map(); // journey request -> node sequence, to avoid an immediate repeat

  // from, to: city indices. options.start: a panorama to start from (when
  // carrying on from where you are). Among routes within NEAR_BEST of the
  // cheapest valid route, one is chosen randomly. The previous route for the
  // same request is avoided when another near-best route exists.
  function plan(from, to, options = {}) {
    if (from === to) return null;
    const direct = cityKm[from][to];
    const wanted = Math.max(2, Math.min(MAX_HOPS, Math.round(direct / KM_PER_HOP) + 2));
    const scale = Math.max(direct, 1000);
    const wander = (b, c) => (WANDER * (cityKm[b][c] + cityKm[c][to] - cityKm[b][to])) / scale;
    // Diverse mode keeps technical quality separate from scenic appeal. It
    // never rewards landmark proximity, and scenery is only a tiny endpoint
    // tie-breaker. Legacy appeal graphs retain their original behaviour.
    const stopPenalty = graph.selectionMode === 'ordinary'
      ? () => 0
      : graph.selectionMode === 'diverse'
        ? (i) => QUALITY * (1 - (nodes[i].quality ?? 1))
        : (i) => DULL * (1 - nodes[i].appeal) + (nodes[i].landmarkMetres <= 320 ? 0 : PLAIN);
    const endpointPenalty = graph.selectionMode === 'diverse'
      ? (i) => stopPenalty(i) + SCENIC_ENDPOINT * (1 - (nodes[i].scenic ?? 0.5))
      : graph.selectionMode === 'ordinary'
        ? () => 0
        : (i) => 3 * stopPenalty(i);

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
          reach[e] = endpointPenalty(a) + cost[e] + wander(from, c);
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
            next[f] = best + cost[f] + stopPenalty(b) + wander(cityB, cityC);
            via[f] = bestE;
          }
        }
        back.push(via);
        reach = next;
      }
      const endings = [];
      for (let e = 0; e < E; e++) {
        if (reach[e] === Infinity) continue;
        const total = reach[e] + endpointPenalty(edgeTo[e]);
        endings.push({ last: e, total });
      }
      endings.sort((a, b) => a.total - b.total);

      // Each possible final edge already holds the cheapest chain that reaches
      // it. Recover the distinct valid chains that are within 5% of the best
      // one; this adds diversity without running the graph search repeatedly.
      const candidates = [];
      const signatures = new Set();
      let best = Infinity;
      for (const ending of endings) {
        if (best < Infinity && ending.total > best * (1 + NEAR_BEST)) break;
        const edges = [ending.last];
        for (let h = back.length - 1; h >= 0; h--) edges.unshift(back[h][edges[0]]);
        const visited = [nodes[edgeFrom[edges[0]]].city, ...edges.map((e) => nodes[edgeTo[e]].city)];
        // A city twice in one trip reads as a mistake.
        if (new Set(visited).size !== visited.length && hops !== 1) continue;
        if (best === Infinity) best = ending.total;
        if (ending.total > best * (1 + NEAR_BEST)) break;
        const signature = [edgeFrom[edges[0]], ...edges.map((e) => edgeTo[e])].join('>');
        if (signatures.has(signature)) continue;
        signatures.add(signature);
        candidates.push({ edges, visited, signature, total: ending.total });
      }
      if (!candidates.length) continue;

      const request = `${from}>${to}@${options.start ?? '*'}`;
      const alternatives = candidates.filter((candidate) => candidate.signature !== previousRoute.get(request));
      const pool = alternatives.length ? alternatives : candidates;
      const chosen = pool[Math.floor(Math.random() * pool.length)];
      previousRoute.set(request, chosen.signature);

      const { edges, visited } = chosen;
      const last = edges.at(-1);
      const stops = edges.map((e) => ({ node: edgeFrom[e], exit: edgeExit[e], entry: edgeEntry[e], cost: cost[e] }));
      stops.push({ node: edgeTo[last] });
      let km = 0;
      for (let i = 1; i < stops.length; i++) km += distanceKm(nodes[stops[i - 1].node], nodes[stops[i].node]);
      return { stops, km, from, to, cities: visited, routeCost: chosen.total, alternatives: candidates.length };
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
