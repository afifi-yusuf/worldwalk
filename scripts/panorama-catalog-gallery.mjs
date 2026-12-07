// Builds a searchable contact sheet for every panorama in the active dataset.
// Thumbnails show the complete 360x180 equirectangular image, consistently,
// rather than CLIP's preferred direction. This makes collection bias easier
// to judge and requires no neural-network inference.

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import sharp from 'sharp';
import { dataRoot, profile, projectRoot, publicRoot } from './workspace.mjs';

const value = (name, fallback) => {
  const i = process.argv.indexOf(`--${name}`);
  return i === -1 ? fallback : process.argv[i + 1];
};
const defaultName = profile ? `panorama-catalog-${profile}` : 'r2-panorama-gallery';
const outputRoot = path.resolve(value('output', path.join(projectRoot, 'out', defaultName)));
const thumbRoot = path.join(outputRoot, 'thumbs');
fs.mkdirSync(thumbRoot, { recursive: true });

const panosFile = path.join(publicRoot, 'panos.json');
if (!fs.existsSync(panosFile)) throw new Error(`${panosFile} is missing.`);
const panos = JSON.parse(fs.readFileSync(panosFile, 'utf8'));
const scoresFile = path.join(dataRoot, 'clip', 'scores.json');
const scores = fs.existsSync(scoresFile) ? JSON.parse(fs.readFileSync(scoresFile, 'utf8')) : {};
const graphFile = path.join(publicRoot, 'graph.json');
const graph = fs.existsSync(graphFile) ? JSON.parse(fs.readFileSync(graphFile, 'utf8')) : null;
const inGraph = new Set(graph?.nodes?.map((node) => node.id) ?? []);

let next = 0, made = 0, missing = 0;
const threads = Math.max(1, Math.min(os.availableParallelism() - 2, 12));
console.log(`${panos.length} panoramas; generating missing 320x160 previews on ${threads} workers`);
await Promise.all(Array.from({ length: threads }, async () => {
  for (let i = next++; i < panos.length; i = next++) {
    const pano = panos[i];
    const source = path.join(publicRoot, 'panos', `${pano.id}.jpg`);
    const target = path.join(thumbRoot, `${pano.id}.jpg`);
    if (!fs.existsSync(source)) {
      missing++;
      continue;
    }
    if (!fs.existsSync(target)) {
      await sharp(source).resize(320, 160, { fit: 'fill' }).jpeg({ quality: 72 }).toFile(target);
      made++;
    }
    const done = i + 1;
    if (done % 250 === 0 || done === panos.length) process.stdout.write(`\r  ${done}/${panos.length}`);
  }
}));
console.log(`\n  ${made} created, ${panos.length - made - missing} reused, ${missing} source images missing`);

const items = panos
  .filter((pano) => fs.existsSync(path.join(thumbRoot, `${pano.id}.jpg`)))
  .map((pano) => ({
    id: pano.id,
    city: pano.place ?? 'Unknown',
    landmark: pano.landmark ?? '',
    metres: Number.isFinite(pano.landmarkMetres) ? pano.landmarkMetres : null,
    appeal: Number.isFinite(scores[pano.id]?.appeal) ? scores[pano.id].appeal : null,
    graph: inGraph.has(pano.id),
    captured: pano.captured ?? '',
  }));

const cities = [...new Set(items.map((item) => item.city))].sort((a, b) => a.localeCompare(b));
const appeals = items.map((item) => item.appeal).filter(Number.isFinite).sort((a, b) => a - b);
const medianAppeal = appeals.length ? appeals[appeals.length >> 1] : null;
const landmarkTagged = items.filter((item) => item.landmark).length;
const landmarkNear = items.filter((item) => item.metres !== null && item.metres <= 320).length;
const escJson = (data) => JSON.stringify(data).replaceAll('<', '\\u003c');

const html = `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Worldwalk panorama catalog</title>
<style>
  :root{color-scheme:dark;font-family:Inter,system-ui,sans-serif;background:#0c0f13;color:#edf1f6}*{box-sizing:border-box}body{margin:0}
  header{position:sticky;top:0;z-index:3;background:#0c0f13ee;backdrop-filter:blur(12px);padding:18px 24px;border-bottom:1px solid #29313b}h1{font-size:23px;margin:0 0 5px}.summary{margin:0 0 15px;color:#aab4c1}
  .controls{display:flex;gap:9px;flex-wrap:wrap}input,select{background:#171d25;color:#edf1f6;border:1px solid #35404d;border-radius:6px;padding:8px 10px}input{min-width:220px}.count{margin-left:auto;align-self:center;color:#e9bd5f;font-weight:700}
  main{padding:20px 24px}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(235px,1fr));gap:13px}.card{background:#151a21;border:1px solid #29323d;border-radius:9px;overflow:hidden;min-width:0}.card:hover{border-color:#d4a84f}
  .card img{display:block;width:100%;aspect-ratio:2/1;object-fit:cover;background:#090b0e}.meta{padding:9px}.top{display:flex;justify-content:space-between;gap:8px}.city{font-weight:700}.appeal{color:#e9bd5f;font-variant-numeric:tabular-nums}.landmark{font-size:12px;color:#aab4c1;margin:5px 0;min-height:15px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.details{display:flex;gap:5px;flex-wrap:wrap}.tag{font-size:10px;background:#252e39;color:#bac6d4;border-radius:10px;padding:3px 6px}.tag.graph{background:#29483c;color:#a8e3c8}code{font-size:10px;color:#768598;display:block;margin-top:7px;overflow:hidden;text-overflow:ellipsis}
  .empty{text-align:center;color:#9ba7b5;padding:80px}.note{font-size:12px;color:#8190a1;margin-top:8px}
</style></head><body>
<header><h1>R2 panorama catalog</h1>
  <p class="summary">${items.length.toLocaleString()} active panoramas · ${cities.length} cities · ${landmarkTagged.toLocaleString()} landmark-tagged · ${landmarkNear.toLocaleString()} within 320 m of their landmark${medianAppeal === null ? '' : ` · median CLIP appeal ${medianAppeal.toFixed(3)}`}</p>
  <div class="controls"><input id="search" placeholder="Search city, landmark or ID">
    <select id="city"><option value="">All cities</option>${cities.map((city) => `<option>${city.replaceAll('&', '&amp;').replaceAll('<', '&lt;')}</option>`).join('')}</select>
    <select id="collection"><option value="all">All panoramas</option><option value="near">Within 320 m of landmark</option><option value="tagged">Landmark-tagged</option><option value="untagged">No landmark tag</option><option value="graph">Retained in current graph</option><option value="outside">Not retained in current graph</option></select>
    <select id="sort"><option value="city">Sort: city</option><option value="appeal-high">Appeal: high to low</option><option value="appeal-low">Appeal: low to high</option><option value="distance">Closest to landmark</option></select>
    <span class="count" id="count"></span></div>
  <div class="note">Every preview shows the complete equirectangular panorama. “Landmark-tagged” means it was collected around that landmark; it does not guarantee the landmark is visible. Click a preview for the full-resolution file.</div>
</header><main><div class="grid" id="grid"></div></main>
<script>
const items=${escJson(items)};
const grid=document.querySelector('#grid'), count=document.querySelector('#count');
const controls=['search','city','collection','sort'].map(id=>document.querySelector('#'+id));
const escapeHtml=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function render(){
  const q=controls[0].value.trim().toLowerCase(), city=controls[1].value, collection=controls[2].value, sort=controls[3].value;
  let shown=items.filter(x=>(!q||[x.id,x.city,x.landmark].some(v=>v.toLowerCase().includes(q)))&&(!city||x.city===city));
  shown=shown.filter(x=>collection==='all'||collection==='near'&&x.metres!==null&&x.metres<=320||collection==='tagged'&&x.landmark||collection==='untagged'&&!x.landmark||collection==='graph'&&x.graph||collection==='outside'&&!x.graph);
  const far=Number.MAX_SAFE_INTEGER;
  shown.sort(sort==='appeal-high'?(a,b)=>(b.appeal??-1)-(a.appeal??-1):sort==='appeal-low'?(a,b)=>(a.appeal??far)-(b.appeal??far):sort==='distance'?(a,b)=>(a.metres??far)-(b.metres??far):(a,b)=>a.city.localeCompare(b.city)||a.id.localeCompare(b.id));
  count.textContent=shown.length.toLocaleString()+' shown';
  grid.innerHTML=shown.length?shown.map(x=>\`<article class="card"><a href="../../public/panos/\${x.id}.jpg" target="_blank"><img loading="lazy" src="thumbs/\${x.id}.jpg"></a><div class="meta"><div class="top"><span class="city">\${escapeHtml(x.city)}</span><span class="appeal">\${x.appeal===null?'—':x.appeal.toFixed(3)}</span></div><div class="landmark">\${x.landmark?escapeHtml(x.landmark)+(x.metres===null?'':' · '+x.metres+' m'):'No landmark tag'}</div><div class="details">\${x.graph?'<span class="tag graph">in graph</span>':''}\${x.captured?'<span class="tag">'+escapeHtml(x.captured)+'</span>':''}</div><code>\${escapeHtml(x.id)}</code></div></article>\`).join(''):'<p class="empty">No panoramas match these filters.</p>';
}
let timer; controls.forEach(control=>control.addEventListener(control.id==='search'?'input':'change',()=>{clearTimeout(timer);timer=setTimeout(render,control.id==='search'?120:0)}));render();
</script></body></html>`;

fs.writeFileSync(path.join(outputRoot, 'index.html'), html);
console.log(`Wrote ${path.join(outputRoot, 'index.html')}`);

