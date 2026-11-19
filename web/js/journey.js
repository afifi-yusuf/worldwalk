// Journey page: plan a route, ride it in the viewer, rate transitions.

import { api } from './api.js';
import { JourneyViewer } from './viewer.js';
import { makeMap, JourneyOverlay } from './map.js';
import { $, $$, el, toast, cityColor, place, fmtDate, qColor } from './ui.js';

export class JourneyPage {
  constructor(app) {
    this.app = app;
    this.panos = [];
    this.byCity = new Map();
    this.from = null;
    this.to = null;
    this.toMode = 'place';
    this.degrees = 1000;
    this.journey = null;
    this.rated = new Set();
    this.lastSeg = -1;
  }

  async init() {
    this.viewer = new JourneyViewer($('#journey-canvas'), { keyboard: true, onFrame: (s) => this.onFrame(s) });
    this.bindControls();
    await this.loadCatalogue();
    const map = makeMap($('#journey-map'), { zoomControl: false });
    if (map) this.overlay = new JourneyOverlay(map);
    this.map = map;
  }

  async loadCatalogue() {
    const st = this.app.status;
    const gm = $('#graph-model');
    if (!gm.options.length) {
      for (const m of st.graphs) gm.append(el('option', { value: m }, m));
      if (st.graphs.includes('dinov2')) gm.value = 'dinov2';
    }
    const tm = $('#text-model');
    tm.innerHTML = '';
    for (const m of st.text_models) tm.append(el('option', { value: m }, m));
    if (st.text_models.includes('embeddinggemma2')) tm.value = 'embeddinggemma2';
    if (!st.text_models.length) tm.append(el('option', { value: '' }, 'none (embed siglip2 / clip / embeddinggemma2)'));
    if (!st.graphs.length) return;
    this.panos = await api.panos(gm.value);
    this.byCity = new Map();
    for (const p of this.panos) {
      const c = p.city || 'Unknown';
      if (!this.byCity.has(c)) this.byCity.set(c, []);
      this.byCity.get(c).push(p);
    }
    const cities = [...this.byCity.keys()].sort();
    for (const sel of [$('#from-city'), $('#to-city')]) {
      sel.innerHTML = '';
      sel.append(el('option', { value: '' }, 'Anywhere'));
      for (const c of cities) sel.append(el('option', { value: c }, `${c} (${this.byCity.get(c).length})`));
    }
    // Default: two different cities so the first journey actually travels.
    if (cities.length > 1) {
      $('#from-city').value = cities.includes('Paris') ? 'Paris' : cities[0];
      const far = ['Tokyo', 'Chamonix', 'San Francisco'].find((c) => cities.includes(c) && c !== $('#from-city').value);
      $('#to-city').value = far || cities[cities.length - 1];
    }
    this.pick('from');
    this.pick('to');
  }

  pick(which, pano = null) {
    const city = $(`#${which}-city`).value;
    const pool = city ? this.byCity.get(city) || [] : this.panos;
    if (!pool.length) return;
    const p = pano ? this.panos.find((x) => x.id === pano) || { id: pano } : pool[Math.floor(Math.random() * pool.length)];
    this[which] = p;
    const box = $(`#${which}-preview`);
    box.innerHTML = '';
    box.append(
      el('img', { src: api.thumbUrl(p.id), alt: '' }),
      el('div', { class: 'meta' }, el('b', {}, place(p)), el('br'), el('span', {}, p.id)),
    );
  }

  setDestination(pano, city) {
    this.setToMode('place');
    if (city && [...$('#to-city').options].some((o) => o.value === city)) $('#to-city').value = city;
    this.pick('to', pano);
  }

  setToMode(mode) {
    this.toMode = mode;
    $$('#to-mode button').forEach((b) => b.classList.toggle('active', b.dataset.mode === mode));
    $('#to-place').hidden = mode !== 'place';
    $('#to-prompt').hidden = mode !== 'prompt';
  }

  bindControls() {
    $('#from-city').addEventListener('change', () => this.pick('from'));
    $('#to-city').addEventListener('change', () => this.pick('to'));
    $('#from-shuffle').addEventListener('click', () => this.pick('from'));
    $('#to-shuffle').addEventListener('click', () => this.pick('to'));
    $$('#to-mode button').forEach((b) => b.addEventListener('click', () => this.setToMode(b.dataset.mode)));
    $$('#length-chips button').forEach((b) =>
      b.addEventListener('click', () => {
        $$('#length-chips button').forEach((x) => x.classList.toggle('active', x === b));
        $('#length-custom').value = '';
        this.degrees = Number(b.dataset.deg);
      }),
    );
    $('#length-custom').addEventListener('input', (e) => {
      const v = Number(e.target.value);
      if (v > 0) {
        this.degrees = v;
        $$('#length-chips button').forEach((x) => x.classList.remove('active'));
      }
    });
    $('#graph-model').addEventListener('change', () => this.loadCatalogue());
    $('#plan-btn').addEventListener('click', () => this.plan());
    for (const id of ['plan', 'lab']) {
      $(`#${id}-collapse`).addEventListener('click', (e) => {
        const panel = $(`#${id}-panel`);
        panel.classList.toggle('collapsed');
        e.target.textContent = panel.classList.contains('collapsed') ? '+' : '–';
      });
    }

    // Blending lab.
    const bindOpt = (id, key, conv = (v) => v, label = null, fmt = (v) => v) => {
      const input = $(id);
      const update = () => {
        const v = input.type === 'checkbox' ? input.checked : conv(input.value);
        this.viewer.setOptions({ [key]: v });
        if (label) $(label).textContent = fmt(v);
      };
      input.addEventListener('input', update);
      input.addEventListener('change', update);
    };
    bindOpt('#opt-method', 'method');
    bindOpt('#opt-align', 'align');
    bindOpt('#opt-color', 'color');
    bindOpt('#opt-linear', 'linear');
    bindOpt('#opt-seams', 'showSeams');
    bindOpt('#opt-width', 'widthScale', Number, '#opt-width-v', (v) => v.toFixed(2));
    bindOpt('#opt-cw', 'colorWindow', Number, '#opt-cw-v', (v) => v.toFixed(2));
    bindOpt('#opt-sw', 'seamWidth', Number, '#opt-sw-v', (v) => `${v}°`);
    bindOpt('#opt-bands', 'bands', Number, '#opt-bands-v', (v) => `${v}`);

    // HUD.
    $('#play-btn').addEventListener('click', () => {
      const on = !this.viewer.autoSpeed;
      this.viewer.setAutoRotate(on ? Number($('#speed').value) : 0);
      this.updatePlay();
    });
    $('#speed').addEventListener('change', () => {
      if (this.viewer.autoSpeed) this.viewer.setAutoRotate(Number($('#speed').value));
      this.viewer.lastAutoSpeed = Number($('#speed').value);
    });
    $('#prev-tr').addEventListener('click', () => this.viewer.jumpTransition(-1));
    $('#next-tr').addEventListener('click', () => this.viewer.jumpTransition(+1));
    $('#track').addEventListener('click', (e) => {
      if (!this.journey) return;
      const r = e.currentTarget.getBoundingClientRect();
      this.viewer.animateTo(((e.clientX - r.left) / r.width) * this.journey.total_degrees, 900);
    });
    $$('#rate-stars button').forEach((b) => b.addEventListener('click', () => this.rate(Number(b.dataset.r))));
    $('#rate-skip').addEventListener('click', () => this.rate(null));
  }

  updatePlay() {
    $('#play-btn').textContent = this.viewer.autoSpeed ? '❚❚' : '▶';
  }

  requestBody() {
    const weights = {};
    $$('.weights input').forEach((i) => { weights[i.dataset.w] = Number(i.value); });
    const body = {
      model: $('#graph-model').value,
      text_model: $('#text-model').value || undefined,
      start: this.from && this.from.id,
      degrees: this.degrees,
      width: Number($('#width').value),
      rot_pref: Number($('#rot-pref').value),
      prompt: $('#style-prompt').value.trim(),
      prompt_weight: Number($('#prompt-weight').value),
      waypoints: $('#waypoints').value.split(',').map((s) => s.trim()).filter(Boolean),
      weights,
    };
    if (this.toMode === 'place') body.end = this.to && this.to.id;
    else body.destination_prompt = $('#to-prompt').value.trim();
    return body;
  }

  async plan() {
    const btn = $('#plan-btn');
    const err = $('#plan-error');
    err.hidden = true;
    btn.disabled = true;
    btn.textContent = 'Planning…';
    try {
      const body = this.requestBody();
      if (this.toMode === 'prompt' && !body.destination_prompt) throw new Error('Describe where you want to end up.');
      const j = await api.journey(body);
      this.show(j);
      history.replaceState(null, '', `#journey/${j.id}`);
    } catch (e) {
      err.textContent = e.message;
      err.hidden = false;
    } finally {
      btn.disabled = false;
      btn.textContent = 'Plan journey';
    }
  }

  async load(id, yaw = null) {
    try {
      this.show(await api.getJourney(id), yaw);
    } catch (e) {
      toast(`Couldn't load journey ${id}: ${e.message}`);
    }
  }

  show(j, yaw = null) {
    this.journey = j;
    this.rated = new Set();
    this.lastSeg = -1;
    this.viewer.setJourney(j, { yaw: yaw ?? 0 });
    $('#journey-empty').hidden = true;
    $('#hud').hidden = false;
    $('#journey-map').hidden = !this.map;
    if (this.overlay) {
      this.map.invalidateSize();
      this.overlay.set(j.segments);
    }
    this.renderItinerary();
    this.renderTrack();
    this.viewer.setAutoRotate(yaw == null ? Number($('#speed').value) : 0);
    this.updatePlay();
    this.viewer.emit(true);
  }

  segRange(i) {
    const j = this.journey;
    const T = j.transitions;
    const a = i === 0 ? 0 : T[i - 1].center;
    const b = i === j.segments.length - 1 ? j.total_degrees : T[i].center;
    return [a, b];
  }

  renderItinerary() {
    const j = this.journey;
    const box = $('#itinerary');
    box.innerHTML = '';
    const s = j.stats;
    const used = j.request && j.request.text_model ? ` · prompts: ${j.request.text_model}` : '';
    box.append(el('div', { class: 'summary', html:
      `<b>${j.segments.length}</b> panoramas · <b>${Math.round(j.total_degrees)}°</b> · <b>${Math.round(s.km_travelled).toLocaleString()} km</b><br>` +
      `mean transition quality <b>${s.mean_quality != null ? s.mean_quality.toFixed(2) : '–'}</b> · matched with ${s.model || j.request.model}${used}` }));
    const exp = el('a', { class: 'export', href: '#', download: '', title: 'Render the whole journey as one long panorama with the current blending settings' }, 'Export as one long image ↓');
    exp.addEventListener('click', () => {
      const o = this.viewer.opts;
      exp.href = `/api/journey/${j.id}/strip.jpg?method=${o.method}&align=${o.align}&color=${o.color}&ppd=4`;
      toast('Rendering the long panorama… (a few seconds)');
    });
    box.append(exp);
    j.segments.forEach((seg, i) => {
      if (i > 0) {
        const t = j.transitions[i - 1];
        const q = t.scores.quality;
        box.append(el('div', { class: 'join' },
          el('div', { class: 'qbar' }, el('i', { style: { width: `${Math.round(q * 100)}%`, background: qColor(q) } })),
          `q ${q.toFixed(2)}`, t.align.scale !== 1 || t.align.dpitch ? ` · ×${t.align.scale.toFixed(2)} ${t.align.dpitch >= 0 ? '+' : ''}${t.align.dpitch.toFixed(1)}°` : ''));
      }
      const [a, b] = this.segRange(i);
      const row = el('div', { class: 'stop', 'data-i': i, onclick: () => this.viewer.animateTo(i === 0 ? 0 : a + Math.min(40, (b - a) / 3), 1100) },
        el('img', { src: api.thumbUrl(seg.pano), alt: '', loading: 'lazy' }),
        el('div', {},
          el('div', { class: 't' }, `${i + 1}. ${place(seg)}`),
          el('div', { class: 's' }, `${Math.round(b - a)}° · ${fmtDate(seg.captured_at) || seg.source}`)));
      box.append(row);
    });
  }

  renderTrack() {
    const j = this.journey;
    const track = $('#track');
    track.querySelectorAll('.seg, .tr').forEach((n) => n.remove());
    const tot = j.total_degrees;
    j.segments.forEach((seg, i) => {
      const [a, b] = this.segRange(i);
      const d = el('div', { class: 'seg', style: { left: `${(a / tot) * 100}%`, width: `${((b - a) / tot) * 100}%`, background: cityColor(seg.city) } },
        el('span', {}, seg.city || ''));
      track.append(d);
    });
    for (const t of j.transitions) {
      track.append(el('div', { class: 'tr', style: { left: `${((t.center - t.width / 2) / tot) * 100}%`, width: `${(t.width / tot) * 100}%` } }));
    }
  }

  onFrame(s) {
    const j = this.journey;
    if (!j) return;
    const tot = j.total_degrees;
    const clamped = Math.max(0, Math.min(tot, s.yaw));
    $('#playhead').style.left = `${(clamped / tot) * 100}%`;
    const beyond = s.yaw > tot ? ` (+${Math.round(s.yaw - tot)}°)` : s.yaw < 0 ? ` (${Math.round(s.yaw)}°)` : '';
    $('#hud-deg').textContent = `${Math.round(clamped)}° / ${Math.round(tot)}°${beyond}`;
    const seg = j.segments[s.segment];
    $('#hud-place').innerHTML = '';
    $('#hud-place').append(place(seg), el('small', {}, [fmtDate(seg.captured_at), seg.camera].filter(Boolean).join(' · ')));
    if (s.segment !== this.lastSeg) {
      this.lastSeg = s.segment;
      $$('#itinerary .stop').forEach((n) => n.classList.toggle('current', Number(n.dataset.i) === s.segment));
      if (this.overlay) this.overlay.highlight(s.segment);
    }
    const meta = $('#hud-meta');
    meta.innerHTML = '';
    if (s.nearest >= 0 && Math.abs(s.yaw - j.transitions[s.nearest].center) < 90) {
      const t = j.transitions[s.nearest];
      const sc = t.scores;
      meta.innerHTML = `<span>transition <b>${s.nearest + 1}/${j.transitions.length}</b></span>` +
        `<span>quality <b style="color:${qColor(sc.quality)}">${sc.quality.toFixed(2)}</b></span>` +
        `<span>structure ncc <b>${sc.ncc_window.toFixed(2)}</b></span>` +
        `<span>ΔE <b>${sc.color_de.toFixed(1)}</b></span>` +
        `<span>zoom <b>×${t.align.scale.toFixed(2)}</b> horizon <b>${t.align.dpitch >= 0 ? '+' : ''}${t.align.dpitch.toFixed(1)}°</b></span>` +
        (t.graph ? `<span>embedding sim <b>${t.graph.sim.toFixed(2)}</b></span>` : '');
    } else {
      const credit = [seg.creator, seg.license].filter(Boolean).join(' · ');
      meta.innerHTML = `<span>panorama <b>${s.segment + 1}/${j.segments.length}</b></span><span>${seg.source}</span>` +
        (credit ? `<span>© ${credit}</span>` : '');
    }
    this.updateRateBox(s);
    this.updatePlay();
  }

  updateRateBox(s) {
    const j = this.journey;
    const box = $('#rate-box');
    if (s.nearest < 0) { box.hidden = true; return; }
    const t = j.transitions[s.nearest];
    const x = s.yaw - t.center;
    const show = x > -t.width / 2 && x < t.width / 2 + 70 && !this.rated.has(s.nearest);
    box.hidden = !show;
    this.rateTarget = s.nearest;
  }

  async rate(r) {
    const i = this.rateTarget;
    if (i == null) return;
    this.rated.add(i);
    $('#rate-box').hidden = true;
    if (r == null) return;
    const t = this.journey.transitions[i];
    const o = this.viewer.opts;
    try {
      await api.rate({
        journey_id: this.journey.id,
        transition: i,
        key: t.key,
        a: t.a,
        b: t.b,
        rating: r,
        method: o.method,
        align: o.align,
        color: o.color,
        linear: o.linear,
        width_scale: o.widthScale,
        scores: { ...t.scores, graph_quality: t.graph && t.graph.quality, sim: t.graph && t.graph.sim },
      });
      toast(`Saved rating ${r}/5 for transition ${i + 1}`);
    } catch (e) {
      toast(`Couldn't save rating: ${e.message}`);
    }
  }
}
