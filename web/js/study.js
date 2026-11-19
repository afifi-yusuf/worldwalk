// Study page: blind two-alternative forced choice between blending conditions.

import { api } from './api.js';
import { JourneyViewer } from './viewer.js';
import { $, $$, el, toast } from './ui.js';

export class StudyPage {
  constructor(app) {
    this.app = app;
    this.trial = null;
    this.count = 0;
    this.next_ = null;
  }

  init() {
    const cam = { yaw: 0, pitch: 0, fov: 90 };
    this.left = new JourneyViewer($('#study-left'), { camera: cam });
    this.right = new JourneyViewer($('#study-right'), { camera: cam, passive: true });
    $$('.choice').forEach((b) => b.addEventListener('click', () => this.answer(b.dataset.c)));
    window.addEventListener('keydown', (e) => {
      if (!$('#page-study').classList.contains('active')) return;
      const map = { ArrowLeft: 'left', ArrowRight: 'right', ArrowDown: 'tie', 1: 'left', 2: 'tie', 3: 'right' };
      if (map[e.key]) { e.preventDefault(); this.answer(map[e.key]); }
    });
    $('#study-results').addEventListener('toggle', (e) => { if (e.target.open) this.stats(); });
    this.load();
  }

  prefetch() {
    this.next_ = api.studyNext().catch(() => null);
  }

  async load() {
    try {
      const t = (await (this.next_ || api.studyNext())) || (await api.studyNext());
      this.next_ = null;
      this.trial = t;
      this.t0 = performance.now();
      const j = t.journey;
      const c = j.transitions[0].center;
      for (const [v, cond] of [[this.left, t.left], [this.right, t.right]]) {
        v.setJourney(j, { yaw: c - 75 });
        v.setOptions({ method: cond.method, align: cond.align, color: cond.color, linear: true, showSeams: false });
      }
      this.left.setSweep(c - 75, c + 75, 18);
      this.prefetch();
    } catch (e) {
      toast(`Study unavailable: ${e.message}`);
    }
  }

  async answer(choice) {
    if (!this.trial) return;
    const t = this.trial;
    this.trial = null;
    try {
      await api.studyAnswer({
        trial: t.trial,
        choice,
        left: t.left,
        right: t.right,
        edge: t.edge,
        model: t.model,
        a: t.journey.segments[0].pano,
        b: t.journey.segments[1].pano,
        key: t.journey.transitions[0].key,
        time_ms: Math.round(performance.now() - this.t0),
      });
      this.count += 1;
      $('#study-count').textContent = `${this.count} judgement${this.count === 1 ? '' : 's'} this session`;
    } catch (e) {
      toast(`Couldn't save: ${e.message}`);
    }
    if ($('#study-results').open) this.stats();
    this.load();
  }

  async stats() {
    const box = $('#study-table');
    try {
      const s = await api.studyStats();
      box.innerHTML = '';
      const rows = Object.entries(s.conditions);
      if (!rows.length) { box.append(el('p', { class: 'nums' }, 'No judgements yet.')); return; }
      const maxBt = Math.max(...rows.map(([, v]) => v.bt_strength));
      const table = el('table', { class: 'results' },
        el('tr', {}, el('th', {}, 'Condition (method | alignment | colour)'), el('th', {}, 'n'), el('th', {}, 'win rate'), el('th', {}, 'Bradley–Terry')));
      for (const [name, v] of rows) {
        table.append(el('tr', {},
          el('td', {}, name),
          el('td', { class: 'num' }, v.n),
          el('td', { class: 'num' }, `${(100 * v.win_rate).toFixed(0)}%`),
          el('td', {}, el('div', { class: 'bar' }, el('i', { style: { width: `${(100 * v.bt_strength) / maxBt}%` } })))));
      }
      box.append(el('p', { class: 'nums' }, `${s.n_judgements} judgements in total (all sessions).`), table);
    } catch (e) {
      box.textContent = e.message;
    }
  }
}
