import { describe, expect, it } from 'vitest';
import { isChunkLoadError } from './staleBuild';

describe('isChunkLoadError', () => {
  it('recognises the errors browsers raise when a chunk from the previous build is gone', () => {
    expect(isChunkLoadError(new TypeError('Failed to fetch dynamically imported module: https://x/assets/AboutPage-abc.js'))).toBe(true); // Chrome
    expect(isChunkLoadError(new TypeError('error loading dynamically imported module: https://x/assets/a.js'))).toBe(true); // Firefox
    expect(isChunkLoadError(new TypeError('Importing a module script failed.'))).toBe(true); // Safari
  });
  it('leaves real rendering bugs alone', () => {
    expect(isChunkLoadError(new TypeError("Cannot read properties of undefined (reading 'map')"))).toBe(false);
    expect(isChunkLoadError(undefined)).toBe(false);
  });
});
