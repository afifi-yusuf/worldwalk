// App shell: status bar, tab routing, lazy page initialisation.

import { api } from './api.js';
import { JourneyPage } from './journey.js';
import { ExplorePage } from './explore.js';
import { StudyPage } from './study.js';
import { $, $$, el, toast } from './ui.js';

const app = {
  status: null,
  pages: {},
  current: null,

  async boot() {
    try {
      this.status = await api.status();
    } catch (e) {
      $('#status').textContent = `server error: ${e.message}`;
      return;
    }
    const s = this.status;
    const nPlaces = Object.keys(s.cities).length;
    $('#status').innerHTML = `<b>${s.panos}</b> panoramas · <b>${nPlaces}</b> places · graphs: <b>${s.graphs.join(', ') || 'none'}</b>`;
    if (!s.graphs.length) this.showSetup();
    this.pages = { journey: new JourneyPage(this), explore: new ExplorePage(this), study: new StudyPage(this) };
    this.inited = {};
    $$('.tabs button').forEach((b) => b.addEventListener('click', () => this.go(b.dataset.page)));
    $('#help-btn').addEventListener('click', () => $('#help').showModal());
    window.addEventListener('keydown', (e) => {
      if (e.key === '?' && !['INPUT', 'TEXTAREA'].includes(e.target.tagName)) $('#help').showModal();
    });
    window.addEventListener('hashchange', () => this.route());
    await this.route();
  },

  showSetup() {
    const hint = $('#setup-hint');
    hint.hidden = false;
    hint.append(
      el('div', {}, this.status.panos ? 'Panoramas are downloaded but there is no transition graph yet. Run:' : 'No data yet. In the worldwalk folder run:'),
      el('code', {}, [
        ...(this.status.panos ? [] : ['uv run worldwalk fetch panoramax --place Paris --max 40', 'uv run worldwalk fetch panoramax --place Chamonix --max 40']),
        'uv run worldwalk level',
        'uv run worldwalk embed --models dinov2,siglip2',
        'uv run worldwalk graph --model dinov2',
      ].join('\n')),
      el('div', {}, 'then reload this page.'),
    );
  },

  async route() {
    const h = location.hash.replace(/^#/, '');
    const [page, arg] = h.split('/');
    const name = ['journey', 'explore', 'study'].includes(page) ? page : 'journey';
    await this.go(name, false);
    if (name === 'journey' && arg && this.status.graphs.length) {
      // #journey/<id>@<yaw> opens a saved journey at a given rotation.
      const [id, yaw] = arg.split('@');
      this.pages.journey.load(id, yaw != null ? Number(yaw) : null);
    }
  },

  async go(name, push = true) {
    $$('.tabs button').forEach((b) => b.classList.toggle('active', b.dataset.page === name));
    $$('.page').forEach((p) => p.classList.toggle('active', p.id === `page-${name}`));
    this.current = name;
    if (push && !location.hash.startsWith(`#${name}`)) history.replaceState(null, '', `#${name}`);
    if (!this.inited[name] && (this.status.graphs.length || name === 'journey')) {
      this.inited[name] = true;
      try {
        if (name !== 'journey' || this.status.graphs.length) await this.pages[name].init();
      } catch (e) {
        console.error(e);
        toast(e.message, 6000);
      }
    }
    if (this.pages[name].shown) this.pages[name].shown();
  },

  useAsDestination(pano, city) {
    this.go('journey');
    this.pages.journey.setDestination(pano, city);
    toast('Destination set. Pick a start and press “Plan journey”.');
  },
};

app.boot();
