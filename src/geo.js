const RAD = Math.PI / 180;

export const located = (pano) => Number.isFinite(pano?.lat) && Number.isFinite(pano?.lon);

export function distanceKm(a, b) {
  const h =
    Math.sin(((b.lat - a.lat) * RAD) / 2) ** 2 +
    Math.cos(a.lat * RAD) * Math.cos(b.lat * RAD) * Math.sin(((b.lon - a.lon) * RAD) / 2) ** 2;
  return 2 * 6371 * Math.asin(Math.sqrt(h));
}

const toVector = ([lon, lat]) => [
  Math.cos(lat * RAD) * Math.cos(lon * RAD),
  Math.cos(lat * RAD) * Math.sin(lon * RAD),
  Math.sin(lat * RAD),
];

// The point a fraction t of the way along the great circle from a to b
// ([lon, lat] pairs). `near` keeps the longitude continuous with a previous
// point so paths can cross the antimeridian.
export function alongGreatCircle(a, b, t, near = a[0]) {
  const va = toVector(a);
  const vb = toVector(b);
  const angle = Math.acos(Math.min(1, Math.max(-1, va[0] * vb[0] + va[1] * vb[1] + va[2] * vb[2])));
  if (angle < 1e-6) return [a[0], a[1]];
  const wa = Math.sin((1 - t) * angle) / Math.sin(angle);
  const wb = Math.sin(t * angle) / Math.sin(angle);
  const v = [0, 1, 2].map((k) => wa * va[k] + wb * vb[k]);
  let lon = Math.atan2(v[1], v[0]) / RAD;
  while (lon - near > 180) lon -= 360;
  while (lon - near < -180) lon += 360;
  return [lon, Math.asin(Math.min(1, Math.max(-1, v[2]))) / RAD];
}

export function greatCircle(a, b, steps = 48) {
  const points = [];
  let near = a[0];
  for (let i = 0; i <= steps; i++) {
    const point = alongGreatCircle(a, b, i / steps, near);
    near = point[0];
    points.push(point);
  }
  return points;
}
