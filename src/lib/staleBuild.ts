/* After a deploy, a tab still running the previous build asks for code chunks
   that no longer exist (404), and the page crashes into the error screen.
   When that happens we reload once to pick up the new build. A 30 s guard
   stops a reload loop if the chunk is missing for some other reason. */

const KEY = 'ng_stale_reload_at';

export const isChunkLoadError = (err: unknown) =>
  /dynamically imported module|Importing a module script failed|error loading dynamically imported|Failed to load module script|ChunkLoadError/i.test(
    err instanceof Error ? `${err.name} ${err.message}` : String(err),
  );

/** Reloads the page unless it already did so in the last 30 s. Returns whether it reloaded. */
export function reloadForNewBuild(): boolean {
  try {
    const last = Number(sessionStorage.getItem(KEY) ?? 0);
    if (Date.now() - last < 30_000) return false;
    sessionStorage.setItem(KEY, String(Date.now()));
  } catch {
    return false;
  }
  window.location.reload();
  return true;
}

export function installStaleBuildRecovery() {
  // Vite fires this when a dynamic import or its preload fails.
  window.addEventListener('vite:preloadError', (e) => {
    if (reloadForNewBuild()) e.preventDefault();
  });
}
