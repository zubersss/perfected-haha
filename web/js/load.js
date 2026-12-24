// Fetch the data pack with honest progress and a download speed.
export const FILES = [['meshes', 'data/meshes.json'], ['textures', 'data/textures.json'], ['ground', 'data/ground.bin'], ['mesh', 'data/mesh.bin'], ['color', 'data/color.bin'], ['surface', 'data/surface.bin']];
export const TOTAL = 12895684; // all six files together, checked in tests/core.test.mjs
export async function loadPack(onProgress = () => {}) {
  const t = performance.now(); let got = 0; const pack = {};
  await Promise.all(FILES.map(async ([k, p]) => { const r = await fetch(new URL('../' + p, import.meta.url)); if (!r.ok) throw new Error(`${p}: ${r.status}`); const rd = r.body.getReader(), parts = []; let n = 0; for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; got += value.length; onProgress(Math.min(1, got / TOTAL)); }
    const all = new Uint8Array(n); let o = 0; for (const x of parts) { all.set(x, o); o += x.length; } pack[k] = p.endsWith('.json') ? JSON.parse(new TextDecoder().decode(all)) : all.buffer; }));
  pack.ground = new Uint16Array(pack.ground); pack.bytes = got; pack.ms = performance.now() - t; return pack;
}
