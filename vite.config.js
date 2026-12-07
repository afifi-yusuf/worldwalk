import fs from 'node:fs';
import { defineConfig } from 'vite';

// Local secrets live in secrets.env (gitignored). Vite only reads .env* files
// by itself, so load the VITE_ entries from secrets.env here.
const secrets = {};
if (fs.existsSync('secrets.env')) {
  for (const line of fs.readFileSync('secrets.env', 'utf8').split(/\r?\n/)) {
    const match = line.match(/^\s*(VITE_\w+)\s*=\s*(.*?)\s*$/);
    if (match) secrets[match[1]] = match[2].replace(/^(['"])(.*)\1$/, '$2');
  }
}

// A deployed site exposes its Mapbox token to every visitor, so the build for
// deployment (scripts/build-site.mjs) never uses the local token. It uses
// VITE_MAPBOX_TOKEN_DEPLOY, a token restricted to the site's address, and
// leaves the maps off when that is not set.
const deploying = Boolean(process.env.WORLDWALK_DEPLOY);
if (deploying) secrets.VITE_MAPBOX_TOKEN = secrets.VITE_MAPBOX_TOKEN_DEPLOY ?? '';
delete secrets.VITE_MAPBOX_TOKEN_DEPLOY;
Object.assign(process.env, secrets);

const profile = (process.env.WORLDWALK_PROFILE ?? '').trim();
if (profile && !/^[a-zA-Z0-9_-]+$/.test(profile)) throw new Error('Invalid WORLDWALK_PROFILE.');

export default defineConfig({
  // The deployment build copies only the images its graph uses.
  publicDir: deploying ? false : profile ? `profiles/${profile}/public` : 'public',
});
