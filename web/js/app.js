// Buttons, full screen, landscape, looking around, results. The tests are in suite.js.
import { loadPack } from './load.js'; import { Suite, SCALE } from './suite.js'; import { Pacer, Resolution } from './control.js';
const $ = id => document.getElementById(id), KEY = 'magus-results', store = { get: () => { try { return localStorage.getItem(KEY); } catch { return null; } }, set: v => { try { localStorage.setItem(KEY, v); } catch {} } };
const show = id => { for (const k of ['home', 'done']) $(k).hidden = k !== id; $('hud').hidden = id !== 'run'; $('leave').hidden = id !== 'look'; };
const turn = () => { $('root').classList.toggle('turned', innerHeight > innerWidth); suite.size(); if (suite.ready && idle && !suite.tiny) rest(); };
const ui = { step: s => { $('step').textContent = s; }, live: l => { const n = performance.now(); if (n - (ui.at || 0) > 500) { ui.at = n; $('fps').textContent = `${l.fps.toFixed(0)} fps${l.gpu ? `, graphics ${l.gpu.toFixed(0)} ms` : ''}, ${l.res} px wide`; } }, saved: t => store.set(t), done: t => { store.set(t); $('out').value = t; $('copied').textContent = ''; $('stop').hidden = true; show('done'); awake?.release?.(); }, lost: why => { ui.step('The graphics chip stopped: ' + why); } };
const suite = new Suite($('view'), ui); let awake = null; suite.fs = suite.lock = suite.wake = 'not tried';
async function stay() { try { awake = await navigator.wakeLock.request('screen'); suite.wake = 'yes'; } catch (e) { suite.wake = `NO (${e.message})`; } }
async function big() { // must be called straight from a tap
  try { await document.documentElement.requestFullscreen({ navigationUI: 'hide' }); suite.fs = 'yes'; } catch (e) { suite.fs = document.fullscreenElement ? 'yes' : `NO (${e.message})`; }
  try { await screen.orientation.lock('landscape'); suite.lock = 'yes'; } catch (e) { suite.lock = `NO (${e.message})`; } await stay();
  await new Promise(r => setTimeout(r, 500)); turn(); }
async function start(kind) { if (ui.busy) return; ui.busy = true; open = false; suite.look = [0, 0]; suite.lines = []; suite.stopped = false; idle = false; await big(); show('run'); $('stop').hidden = kind !== 'heat'; try { await suite[kind](); } catch (e) { suite.say('stopped early', String(e.stack || e).slice(0, 500)); suite.finish(); } ui.busy = false; }
let idle = true, open = false;
/** The canyon itself, held at 30 pictures a second. Behind the menu it is drawn smaller. */
async function rest() {
  if (suite.gpuError) return; const pace = new Pacer(30), k = open ? .8 : .6, ctl = new Resolution({ start: SCALE, max: SCALE, budget: 24, min: .55 }); suite.setOut(k, SCALE); suite.sim.run(false); let last = 0; const me = rest.run = (rest.run || 0) + 1;
  const loop = n => { if (!idle || suite.lost || me !== rest.run) return; requestAnimationFrame(loop); if (suite.queued >= 2 || !pace.tick(n)) return; const step = last ? n - last : 33; last = n; const a = performance.now(); suite.r.frame(suite.state('still', Math.min(.05, step / 1000)), {}); const cpu = performance.now() - a, q = performance.now(); suite.queued++; suite.gpu.device.queue.onSubmittedWorkDone().then(() => { suite.queued--; if (!suite.r.timed) suite.gpuMs = performance.now() - q; }, () => { suite.queued--; }); if (ctl.feed(step, suite.gpuMs || 0, cpu)) suite.setOut(k, ctl.scale); };
  requestAnimationFrame(loop); }
async function enter() { if (ui.busy) return; open = true; await big(); show('look'); suite.look = [0, 0]; rest(); $('leave').classList.remove('faint'); setTimeout(() => $('leave').classList.add('faint'), 5000); }
function leave() { open = false; suite.look = [0, 0]; show('home'); awake?.release?.(); rest(); }
{ let p = null; const v = $('view'); v.onpointerdown = e => { if (!open) return; p = [e.clientX, e.clientY]; v.setPointerCapture(e.pointerId); $('leave').classList.remove('faint'); }; v.onpointerup = v.onpointercancel = () => { p = null; $('leave').classList.add('faint'); };
  v.onpointermove = e => { if (!p || !open) return; let dx = e.clientX - p[0], dy = e.clientY - p[1]; p = [e.clientX, e.clientY]; if ($('root').classList.contains('turned')) [dx, dy] = [dy, -dx]; const L = suite.look, c = (x, a, b) => Math.min(b, Math.max(a, x)), s = 1.1 / Math.max(300, v.clientWidth); suite.look = [c(L[0] - dx * s, -.75, .75), c(L[1] - dy * s, -.35, .5)]; }; }
$('look').onclick = enter; $('leave').onclick = leave;
$('quick').onclick = () => start('quick'); $('heat').onclick = () => start('heat'); $('stop').onclick = () => { suite.stopped = true; }; $('back').onclick = () => { if (suite.lost) return location.reload(); show('home'); idle = true; rest(); $('again').hidden = !store.get(); };
$('again').onclick = () => { $('out').value = store.get() || ''; show('done'); };
$('copy').onclick = async () => { const o = $('out'); let ok = false; try { await navigator.clipboard.writeText(o.value); ok = true; } catch { o.focus(); o.select(); try { ok = document.execCommand('copy'); } catch {} } $('copied').textContent = ok ? 'Copied. Paste it into the chat.' : 'The browser refused. The text is selected: press and hold it, then tap Copy.'; };
addEventListener('resize', turn); document.addEventListener('visibilitychange', () => { if (!ui.busy) return; if (document.hidden) suite.say('note', 'the page went to the background during the test'); else stay(); });
if (location.hash === '#tiny') suite.tiny = true; // only for automatic checks on a computer without a graphics chip
window.magus = suite; turn();
try { const pack = await loadPack(p => { $('bar').firstElementChild.style.width = p * 100 + '%'; }); $('note').textContent = 'Starting graphics and worker threads'; const ok = await suite.open(pack); $('bar').hidden = true; $('go').hidden = $('tips').hidden = $('more').hidden = false; $('again').hidden = !store.get(); $('note').textContent = ok ? 'The first place, drawn live by your phone.' : `This phone or browser cannot draw it: WebGPU is not available (${suite.gpuError}).`; if (!suite.tiny) rest(); suite.ready = true; } catch (e) { $('note').textContent = 'Could not start: ' + e.message; suite.failed = String(e.stack || e); }
