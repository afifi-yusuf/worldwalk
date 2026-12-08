# worldwalk

A 360° panorama viewer where turning in place carries you around the world. Pick a start and a destination; keep turning right, and each street blends into a visually similar street in another city until you arrive.

**Try it: https://worldwalk-4dp.pages.dev/**

A trip can be linked directly, for example [Paris to Kyoto](https://worldwalk-4dp.pages.dev/?from=Paris&to=Kyoto). The route is chosen at random among the near-best ones, so the same link can show a different trip each time.

CS 180/280A final project, Fall 2026.

## How it works

1. **Data.** About 3,900 street-level 360° panoramas from Mapillary, collected around landmarks in 60-odd cities and re-projected so the horizon is level.
2. **Seams.** For two panoramas in different cities, we search for the pair of headings where they join best: pixel difference inside the strip the blend covers, plus how unlike the two sides look to CLIP and DINOv2.
3. **Graph.** 1,836 panoramas in 54 cities; each keeps its best seam to every other city.
4. **Trip.** The route is planned in the browser when you choose the two cities: a chain of seams that pays for seam quality, detours and long waits.
5. **Blend.** Multi-band blending in a shader, a cut bent along the path where the two pictures differ least, and colour matching near the join.

## Controls

- **Desktop:** drag or use `←` `→` to turn, scroll to zoom, `Space` to auto-turn, `L` to change the look.
- **Phone:** drag, or tap **Motion** and hold the phone up like a window: turning around turns the view. iPhones ask for permission first.
- **Headset:** **Enter VR** appears when the browser reports a WebXR headset; turning your head is travelling.

## Where everything is

| What | Where |
| --- | --- |
| Live site | https://worldwalk-4dp.pages.dev/ |
| Data (panoramas, thumbnails, graph, CLIP and DINOv2 data) | Cloudflare R2: https://pub-e5f32eeee60c4e7991820d414589e272.r2.dev (list of files: [`web/files.txt`](https://pub-e5f32eeee60c4e7991820d414589e272.r2.dev/web/files.txt)) |
| Viewer | `src/`, `index.html` |
| Data pipeline | `scripts/` |
| Full pipeline, experiments and earlier notes | [docs/development.md](docs/development.md) |

The repository holds code only. The images and everything computed from them live in the R2 bucket:

| In the bucket | Contents |
| --- | --- |
| `web/panos/` | upright 4096 × 2048 panoramas, and `thumbs/` for the ones in the graph |
| `web/graph.json` | the seam graph the viewer loads |
| `web/panos.json`, `web/panos.csv` | position, heading, landmark and credit of every panorama |
| `web/clip/`, `web/dino/` | cached CLIP and DINOv2 data, so the graph can be rebuilt without running the models |
| `mapillary/` | full-size originals of the first 1,200 panoramas |

## Run it locally

```bash
npm install
node scripts/share-data.mjs pull   # about 4.4 GB from R2, no account needed
npm run dev
```

Open the address Vite prints. The pull can be interrupted and run again. The maps are optional and need `VITE_MAPBOX_TOKEN=...` in `secrets.env`.

To rebuild the graph, collect new panoramas or compare selection modes, see [docs/development.md](docs/development.md).

## Credits

Panoramas are from [Mapillary](https://www.mapillary.com) contributors, licensed CC BY-SA; each one is credited in the viewer. Maps by Mapbox.
