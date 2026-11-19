// Explore page: browse panoramas, inspect graph neighbours, compare embedding
// models side by side, and search by text prompt.

import { api } from './api.js';
import { JourneyViewer } from './viewer.js';
import { makeMap, dot } from './map.js';
import { $, $$, el, toast, place, fmtDate, qColor, wrap360 } from './ui.js';

export class ExplorePage {
  constructor(app) {
    this.app = app;
    this.pano = null;
    this.view = -1;
    this.mode = 'pano';
    this.sub = 'neighbors';
  }

  async init() {
    const st = this.app.status;
    this.viewer = new JourneyViewer($('#explore-canvas'), { keyboard: true, onFrame: (s) => this.onFrame(s) });
    for (const [sel, list, pref] of [['#nb-model', st.graphs, 'dinov2'], ['#search-model', st.text_models, 'embeddinggemma2']]) {
      const s = $(sel);
      s.innerHTML = '';
      for (const m of list) s.append(el('option', { value: m }, m));
      if (list.includes(pref)) s.value = pref;
    }
    $('#nb-model').addEventListener('change', () => this.loadNeighbors(true));
    $$('.subtabs button').forEach((b) => b.addEventListener('click', () => this.showSub(b.dataset.sub)));
    $('#search-form').addEventListener('submit', (e) => { e.preventDefault(); this.search(); });
    $('#explore-back').addEventListener('click', () => this.open(this.pano, this.viewer.yaw));
    // Manual pairs: pin the view you face as A, then blend into any other view.
    $('#pin-btn').addEventListener('click', () => {
      if (this.mode !== 'pano' || !this.pano) return;
      this.pinned = { pano: this.pano, yaw: wrap360(this.viewer.yaw), city: this.meta && this.meta.city };
      $('#pin-btn').textContent = `📌 A: ${this.pinned.city || this.pano} @ ${Math.round(this.pinned.yaw)}°`;
      this.updatePinUI();
      toast('Pinned. Open another panorama, face the view you want, then press “Blend A → this view”.');
    });
    $('#blend-btn').addEventListener('click', () => {
      if (!this.pinned || !this.pano) return;
      this.previewPair(this.pinned.pano, this.pinned.yaw, this.pano, wrap360(this.viewer.yaw));
    });
    this.panos = await api.panos();
    this.map = makeMap($('#explore-map'));
    if (this.map) {
      const pts = [];
      for (const p of this.panos) {
        if (p.lat == null) continue;
        pts.push([p.lat, p.lon]);
        dot(p.lat, p.lon, p.city).bindTooltip(`${p.city || ''}`, { direction: 'top' })
          .on('click', () => this.open(p.id, 0)).addTo(this.map);
      }
      if (pts.length) this.map.fitBounds(L.latLngBounds(pts).pad(0.1));
    }
    if (this.panos.length) this.open(this.panos[Math.floor(Math.random() * this.panos.length)].id, 0);
  }

  shown() {
    if (this.map) setTimeout(() => this.map.invalidateSize(), 50);
  }

  async open(id, yaw = 0) {
    this.pano = id;
    this.mode = 'pano';
    $('#explore-back').hidden = true;
    const meta = await api.pano(id);
    this.meta = meta;
    this.viewer.setPano(id, yaw, { level: meta.level, city: meta.city, country: meta.country });
    this.viewer.setAutoRotate(0);
    this.view = -1;
    this.onFrame(this.viewer.state());
    this.updatePinUI();
    $('#explore-caption').innerHTML = '';
    $('#explore-caption').append(el('b', {}, place(meta)), ` · ${fmtDate(meta.captured_at)} · ${meta.camera || meta.source} · ${id}`);
    if (this.map && meta.lat != null) this.map.panTo([meta.lat, meta.lon]);
  }

  currentView() {
    return Math.round(wrap360(this.viewer.yaw) / 45) % 8;
  }

  onFrame() {
    if (this.mode !== 'pano' || !this.pano) return;
    const v = this.currentView();
    if (v !== this.view) {
      this.view = v;
      clearTimeout(this._t);
      this._t = setTimeout(() => this.refreshSub(), 250);
    }
  }

  showSub(name) {
    this.sub = name;
    $$('.subtabs button').forEach((b) => b.classList.toggle('active', b.dataset.sub === name));
    $$('.explore-tabs .sub').forEach((s) => s.classList.toggle('active', s.id === `sub-${name}`));
    this.refreshSub();
  }

  refreshSub() {
    if (this.sub === 'neighbors') this.loadNeighbors();
    else if (this.sub === 'compare') this.loadCompare();
  }

  async loadNeighbors() {
    if (!this.pano || !$('#nb-model').value) return;
    const box = $('#nb-cards');
    $('#nb-label').textContent = `Best transitions out of view ${this.view} (${this.view * 45}°)`;
    try {
      const res = await api.neighbors(this.pano, { model: $('#nb-model').value, view: this.view, k: 16 });
      box.innerHTML = '';
      for (const n of res.neighbors) {
        box.append(el('div', { class: 'card' },
          el('img', { src: api.viewUrl(n.to, n.to_yaw), alt: '', loading: 'lazy', onclick: () => this.preview(n.yaw, n.to, n.to_yaw) }),
          el('div', { class: 'body' },
            el('div', { class: 'title' }, place(n), el('span', { class: 'badge', style: { color: qColor(n.quality) } }, n.quality.toFixed(2))),
            el('div', { class: 'nums' }, `sim ${n.sim.toFixed(2)} · struct ${n.struct.toFixed(2)} · layout ${n.layout.toFixed(2)} · ΔE ${n.color.toFixed(0)}`),
            el('div', { class: 'actions' },
              el('button', { onclick: () => this.preview(n.yaw, n.to, n.to_yaw) }, 'Preview'),
              el('button', { onclick: () => this.open(n.to, n.to_yaw) }, 'Open'),
              el('button', { onclick: () => this.app.useAsDestination(n.to, n.city) }, 'Go here'))),
        ));
      }
      if (!res.neighbors.length) box.append(el('div', { class: 'nums' }, 'No outgoing edges from this view.'));
    } catch (e) {
      box.innerHTML = '';
      box.append(el('div', { class: 'nums' }, e.message));
    }
  }

  async loadCompare() {
    if (!this.pano) return;
    const box = $('#compare');
    box.innerHTML = '';
    box.append(el('div', { class: 'nums' }, 'Loading…'));
    try {
      const res = await api.retrieve(this.pano, { view: this.view, k: 6 });
      box.innerHTML = '';
      const query = el('div', { class: 'col' }, el('h3', {}, 'query'),
        el('div', { class: 'item' }, el('img', { src: api.viewUrl(this.pano, this.view * 45), alt: '' }),
          el('div', { class: 'cap' }, `view ${this.view}`)));
      box.append(query);
      for (const [model, items] of Object.entries(res.results)) {
        const col = el('div', { class: 'col' }, el('h3', {}, model));
        for (const it of items) {
          col.append(el('div', { class: 'item' },
            el('img', { src: api.viewUrl(it.pano, it.yaw), alt: '', loading: 'lazy', onclick: () => this.preview(this.view * 45, it.pano, it.yaw) }),
            el('div', { class: 'cap' }, `${it.city || ''} · ${it.sim.toFixed(3)}`)));
        }
        box.append(col);
      }
    } catch (e) {
      box.innerHTML = '';
      box.append(el('div', { class: 'nums' }, e.message));
    }
  }

  async search() {
    const q = $('#search-q').value.trim();
    if (!q) return;
    const box = $('#search-cards');
    box.innerHTML = '';
    box.append(el('div', { class: 'nums' }, 'Searching… (the first query loads the text model)'));
    try {
      const res = await api.search(q, { model: $('#search-model').value, k: 24 });
      box.innerHTML = '';
      for (const r of res.results) {
        box.append(el('div', { class: 'card' },
          el('img', { src: api.viewUrl(r.pano, r.yaw), alt: '', loading: 'lazy', onclick: () => this.open(r.pano, r.yaw) }),
          el('div', { class: 'body' },
            el('div', { class: 'title' }, r.city || '', el('span', { class: 'badge' }, r.score.toFixed(3))),
            el('div', { class: 'actions' },
              el('button', { onclick: () => this.open(r.pano, r.yaw) }, 'Open'),
              el('button', { onclick: () => this.app.useAsDestination(r.pano, r.city) }, 'Go here')))));
      }
    } catch (e) {
      box.innerHTML = '';
      box.append(el('div', { class: 'nums' }, e.message));
    }
  }

  updatePinUI() {
    $('#blend-btn').hidden = !(this.pinned && this.mode === 'pano' && this.pano && this.pinned.pano !== this.pano);
  }

  preview(yawA, b, yawB) {
    return this.previewPair(this.pano, yawA, b, yawB);
  }

  async previewPair(a, yawA, b, yawB) {
    try {
      const j = await api.pair(a, yawA, b, yawB, 60);
      this.mode = 'pair';
      $('#explore-back').hidden = false;
      this.updatePinUI();
      const c = j.transitions[0].center;
      this.viewer.setJourney(j, { yaw: c - 80 });
      this.viewer.setSweep(c - 80, c + 80, 22);
      const t = j.transitions[0];
      $('#explore-caption').innerHTML = '';
      $('#explore-caption').append(el('b', {}, `${place(j.segments[0])} → ${place(j.segments[1])}`),
        ` · quality ${t.scores.quality.toFixed(2)} · zoom ×${t.align.scale.toFixed(2)} · horizon ${t.align.dpitch.toFixed(1)}°`);
    } catch (e) {
      toast(e.message);
    }
  }
}
