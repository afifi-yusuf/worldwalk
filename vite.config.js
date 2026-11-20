import fs from 'node:fs';
import { defineConfig } from 'vite';

// Local secrets live in secrets.env (gitignored). Vite only reads .env* files
// by itself, so load the VITE_ entries from secrets.env here.
if (fs.existsSync('secrets.env')) {
  for (const line of fs.readFileSync('secrets.env', 'utf8').split(/\r?\n/)) {
    const match = line.match(/^\s*(VITE_\w+)\s*=\s*(.*?)\s*$/);
    if (match) process.env[match[1]] = match[2].replace(/^(['"])(.*)\1$/, '$2');
  }
}

export default defineConfig({});
