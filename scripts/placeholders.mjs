// Made-up positions, only used while the dataset has no positions.csv. The
// i-th panorama (in whatever order the caller uses) is placed near one of a
// few world cities so the globe has something to show.
const CITIES = [
  [42.3314, -83.0458, 'Detroit'],
  [19.4326, -99.1332, 'Mexico City'],
  [-23.5505, -46.6333, 'São Paulo'],
  [48.8566, 2.3522, 'Paris'],
  [30.0444, 31.2357, 'Cairo'],
  [19.076, 72.8777, 'Mumbai'],
  [35.6762, 139.6503, 'Tokyo'],
  [-33.8688, 151.2093, 'Sydney'],
];

export function placeholderPosition(i, total) {
  const perCity = Math.ceil(total / CITIES.length);
  const [lat, lon, place] = CITIES[Math.floor(i / perCity)];
  const noise = (n) => ((Math.sin((i + 1) * n) * 43758.5453) % 1) * 0.04; // repeatable jitter
  return { lat: lat + noise(12.9898), lon: lon + noise(78.233), heading: (i * 47) % 360, place, placeholder: true };
}
