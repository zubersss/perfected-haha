// Split Rapier's single file (WebAssembly hidden in text) into rapier.js + rapier.wasm, so the browser can stream and cache the compiled code.
// usage: node tools/get_rapier.mjs <node_modules dir>
import { readFileSync, writeFileSync } from 'node:fs';
const src = readFileSync(`${process.argv[2]}/@dimforge/rapier3d-simd-compat/dist/rapier.mjs`, 'utf8');
const m = src.match(/\w+\.toByteArray\("(AGFzbQ[^"]+)"\)\.buffer/); if (!m) throw new Error('Rapier layout changed');
writeFileSync('web/lib/rapier.wasm', Buffer.from(m[1], 'base64'));
writeFileSync('web/lib/rapier.js', '// Rapier 0.21.0 (Apache-2.0), https://rapier.rs. WebAssembly moved to rapier.wasm; set globalThis.RAPIER_WASM to its bytes before init().\n' + src.replace(m[0], 'globalThis.RAPIER_WASM').replace(/\n\/\/# sourceMappingURL=.*/, ''));
