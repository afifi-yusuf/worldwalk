// Convenient, reproducible build of this branch's recommended graph.
// Every value can still be overridden by setting the environment variable.
process.env.SELECTION_MODE ??= 'diverse';
process.env.MIN_QUALITY ??= '0.35';
process.env.MIN_USABLE_VIEWS ??= '3';
process.env.SCENIC_PER_CITY ??= '10';
process.env.MAX_PER_CITY ??= '70';
process.env.GRAPH_MODES ??= 'both';
process.env.GRAPH_FILE ??= 'graph-r2-diverse.json';

await import('./build-graph.mjs');

