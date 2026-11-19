// Thin wrappers around the WorldWalk HTTP API.

async function json(r) {
  if (!r.ok) {
    let msg = r.statusText;
    try {
      const body = await r.json();
      msg = body.detail || msg;
    } catch (_) { /* not JSON */ }
    throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
  }
  return r.json();
}

const get = (url) => fetch(url).then(json);
const post = (url, body) =>
  fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }).then(json);
const qs = (o) =>
  Object.entries(o)
    .filter(([, v]) => v !== undefined && v !== null && v !== '')
    .map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(v)}`)
    .join('&');

export const api = {
  status: () => get('/api/status'),
  panos: (model) => get(`/api/panos?${qs({ in_graph: model })}`),
  pano: (id) => get(`/api/panos/${id}`),
  imageUrl: (id) => `/api/panos/${id}/image`,
  thumbUrl: (id) => `/api/panos/${id}/thumb`,
  viewUrl: (id, yaw, w = 240, h = 150, fov = 90) => `/api/panos/${id}/view?${qs({ yaw: yaw.toFixed(1), w, h, fov })}`,
  random: (params = {}) => get(`/api/random?${qs(params)}`),
  neighbors: (id, params = {}) => get(`/api/neighbors/${id}?${qs(params)}`),
  retrieve: (id, params = {}) => get(`/api/retrieve/${id}?${qs(params)}`),
  search: (q, params = {}) => get(`/api/search?${qs({ q, ...params })}`),
  journey: (body) => post('/api/journey', body),
  getJourney: (id) => get(`/api/journey/${id}`),
  pair: (a, yawA, b, yawB, width = 60) => get(`/api/pair?${qs({ a, b, yaw_a: yawA, yaw_b: yawB, width })}`),
  rate: (body) => post('/api/ratings', body),
  studyNext: (model) => get(`/api/study/next?${qs({ model })}`),
  studyAnswer: (body) => post('/api/study', body),
  studyStats: () => get('/api/study/stats'),
};
