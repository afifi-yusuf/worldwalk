import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const projectRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

export const profile = (process.env.WORLDWALK_PROFILE ?? '').trim();
if (profile && !/^[a-zA-Z0-9_-]+$/.test(profile)) {
  throw new Error('WORLDWALK_PROFILE may contain only letters, numbers, underscores and hyphens.');
}

// A profile gives an experiment its own data, embedding cache and public files.
// With no profile, all existing paths and deployment behaviour stay unchanged.
export const workspaceRoot = profile ? path.join(projectRoot, 'profiles', profile) : projectRoot;
export const dataRoot = path.join(workspaceRoot, 'data');
export const publicRoot = path.join(workspaceRoot, 'public');

