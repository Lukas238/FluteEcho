const TAU = Math.PI * 2;
const FLUTE_LO = 262, FLUTE_HI = 2093;
const YIN_THRESHOLD = 0.15;
const NOTE_TOL = 0.03;
const STATUS_EVERY_BLOCKS = 12;
const TANH_BIAS = Math.tanh(0.3);
const TANH_BD = Math.tanh(0.15);

function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }
function dbToLin(db) { return Math.pow(10, db / 20); }
function onePoleCoef(hz) { return 1 - Math.exp(-TAU * hz / sampleRate); }
function timeCoef(sec) { return 1 - Math.exp(-1 / (Math.max(1e-4, sec) * sampleRate)); }
function nextPow2(n) { let p = 1; while (p < n) p <<= 1; return p; }
function softClip(x) {
  const a = Math.abs(x);
  if (a <= 0.8) return x;
  const s = 0.8 + 0.2 * Math.tanh((a - 0.8) / 0.2);
  return x < 0 ? -s : s;
}

class Biquad {
  constructor() { this.b0 = 1; this.b1 = 0; this.b2 = 0; this.a1 = 0; this.a2 = 0; this.z1 = 0; this.z2 = 0; }
  lowpass(fc, q) {
    const w = TAU * clamp(fc, 10, sampleRate * 0.45) / sampleRate;
    const cs = Math.cos(w), al = Math.sin(w) / (2 * q), a0 = 1 + al;
    this.b0 = (1 - cs) / 2 / a0; this.b1 = (1 - cs) / a0; this.b2 = this.b0;
    this.a1 = -2 * cs / a0; this.a2 = (1 - al) / a0;
    return this;
  }
  bandpass(fc, q) {
    const w = TAU * clamp(fc, 10, sampleRate * 0.45) / sampleRate;
    const cs = Math.cos(w), al = Math.sin(w) / (2 * q), a0 = 1 + al;
    this.b0 = al / a0; this.b1 = 0; this.b2 = -al / a0;
    this.a1 = -2 * cs / a0; this.a2 = (1 - al) / a0;
    return this;
  }
  peaking(fc, q, db) {
    const A = Math.pow(10, db / 40), w = TAU * clamp(fc, 10, sampleRate * 0.45) / sampleRate;
    const cs = Math.cos(w), al = Math.sin(w) / (2 * q), a0 = 1 + al / A;
    this.b0 = (1 + al * A) / a0; this.b1 = -2 * cs / a0; this.b2 = (1 - al * A) / a0;
    this.a1 = -2 * cs / a0; this.a2 = (1 - al / A) / a0;
    return this;
  }
  process(x) {
    const y = this.b0 * x + this.z1;
    this.z1 = this.b1 * x - this.a1 * y + this.z2;
    this.z2 = this.b2 * x - this.a2 * y;
    return y;
  }
}

class Allpass {
  constructor(len, g) { this.buf = new Float32Array(Math.max(1, len)); this.i = 0; this.g = g; }
  process(x) {
    const d = this.buf[this.i];
    const w = x + this.g * d;
    this.buf[this.i] = w;
    this.i = this.i + 1 === this.buf.length ? 0 : this.i + 1;
    return d - this.g * w;
  }
}

// Two-tap granular delay-line shifter, sin-windowed (constant power for the diffuse reverb signal).
class PitchShifter {
  constructor(ratio, windowMs) {
    this.win = windowMs * sampleRate / 1000;
    const size = nextPow2(Math.ceil(this.win) + 4);
    this.buf = new Float32Array(size); this.mask = size - 1; this.w = 0;
    this.phase = 0; this.step = (1 - ratio) / this.win;
  }
  setRatio(ratio) { this.step = (1 - ratio) / this.win; }
  tap(p) {
    const rp = this.w - (p * this.win + 1);
    const i = Math.floor(rp), f = rp - i;
    const a = this.buf[i & this.mask];
    return a + (this.buf[(i + 1) & this.mask] - a) * f;
  }
  process(x) {
    this.buf[this.w] = x;
    let p = this.phase + this.step; p -= Math.floor(p); this.phase = p;
    let p2 = p + 0.5; if (p2 >= 1) p2 -= 1;
    const y = this.tap(p) * Math.sin(Math.PI * p) + this.tap(p2) * Math.sin(Math.PI * p2);
    this.w = (this.w + 1) & this.mask;
    return y;
  }
}

// 8-line Householder FDN hall with pre-delay, loop low-cut, +12 st shimmer and a BigSky-style Hold
// (input muted, loop made lossless and undamped so the tail sustains indefinitely).
class HallShimmer {
  constructor() {
    const sr = sampleRate;
    this.pre = new Float32Array(nextPow2(Math.round(0.03 * sr) + 2)); this.preMask = this.pre.length - 1;
    this.preW = 0; this.preD = Math.round(0.022 * sr);
    this.diff = [3.1, 4.7, 7.3, 11.9].map(ms => new Allpass(Math.round(ms * sr / 1000), 0.65));
    this.len = [53.1, 61.7, 71.9, 83.3, 97.1, 109.7, 127.3, 141.1].map(ms => ms * sr / 1000);
    this.md = sr * 0.0006;
    const maxMd = sr * 0.0025;
    this.bufs = this.len.map(l => new Float32Array(nextPow2(Math.ceil(l + 2 * maxMd) + 4)));
    this.mask = this.bufs.map(b => b.length - 1);
    this.wi = new Int32Array(8);
    this.o = new Float32Array(8);
    this.mods = new Float32Array(8);
    this.g = new Float32Array(8);
    this.damp = new Float32Array(8); this.dampA = onePoleCoef(6500);
    this.hp = new Float32Array(8); this.hpA = onePoleCoef(70);
    this.l1c = 1; this.l1s = 0; this.l2c = 1; this.l2s = 0;
    const w1 = TAU * 0.31 / sr, w2 = TAU * 0.47 / sr;
    this.r1c = Math.cos(w1); this.r1s = Math.sin(w1); this.r2c = Math.cos(w2); this.r2s = Math.sin(w2);
    this.shifter = new PitchShifter(2, 90);
    this.shLp1 = 0; this.shLp2 = 0; this.shHp = 0;
    this.shLpA = onePoleCoef(5000); this.shHpA = onePoleCoef(250);
    this.shState = 0; this.shimmer = 0;
    this.hold = false; this.holdRamp = 0; this.holdA = timeCoef(0.25);
    this.setDecay(5);
    this.outL = 0; this.outR = 0;
  }
  setDecay(t60) {
    this.t60 = t60;
    for (let k = 0; k < 8; k++) this.g[k] = Math.pow(10, -3 * (this.len[k] / sampleRate) / t60);
  }
  setDamp(hz) { this.dampA = onePoleCoef(hz); }
  // Delay-line modulation depth as a multiple of the default 0.6 ms (max ~4).
  setMod(v) { this.md = sampleRate * 0.0006 * clamp(v, 0, 4); }
  read(k, delay) {
    const b = this.bufs[k], m = this.mask[k];
    const rp = this.wi[k] - delay;
    const i = Math.floor(rp), f = rp - i;
    const a = b[i & m];
    return a + (b[(i + 1) & m] - a) * f;
  }
  process(x) {
    this.holdRamp += this.holdA * ((this.hold ? 1 : 0) - this.holdRamp);
    const h = this.holdRamp;
    this.pre[this.preW] = x;
    const pd = this.pre[(this.preW - this.preD) & this.preMask];
    this.preW = (this.preW + 1) & this.preMask;

    let s = this.shimmer * (1 - h) * this.shState;
    s = s / (1 + Math.abs(s));
    let v = pd * (1 - h) + s;
    for (let k = 0; k < 4; k++) v = this.diff[k].process(v);

    let c = this.l1c * this.r1c - this.l1s * this.r1s, sn = this.l1c * this.r1s + this.l1s * this.r1c;
    let nr = 1.5 - 0.5 * (c * c + sn * sn); this.l1c = c * nr; this.l1s = sn * nr;
    c = this.l2c * this.r2c - this.l2s * this.r2s; sn = this.l2c * this.r2s + this.l2s * this.r2c;
    nr = 1.5 - 0.5 * (c * c + sn * sn); this.l2c = c * nr; this.l2s = sn * nr;
    const md = this.md, mods = this.mods;
    mods[0] = this.l1c; mods[1] = this.l1s; mods[2] = -this.l1c; mods[3] = -this.l1s;
    mods[4] = this.l2c; mods[5] = this.l2s; mods[6] = -this.l2c; mods[7] = -this.l2s;

    const o = this.o, da = this.dampA + (1 - this.dampA) * h;
    let sum = 0;
    for (let k = 0; k < 8; k++) {
      let y = this.read(k, this.len[k] + md * (1 + mods[k]));
      y = this.damp[k] += da * (y - this.damp[k]);
      this.hp[k] += this.hpA * (y - this.hp[k]);
      y -= this.hp[k] * (1 - h);
      o[k] = y; sum += y;
    }
    const hh = sum * 0.25;
    for (let k = 0; k < 8; k++) {
      const gk = this.g[k] + (0.99995 - this.g[k]) * h;
      const val = ((k & 1) ? -v : v) * 0.35 + (o[k] - hh) * gk;
      this.bufs[k][this.wi[k]] = val;
      this.wi[k] = (this.wi[k] + 1) & this.mask[k];
    }
    this.outL = (o[0] - o[2] + o[4] - o[6]) * 0.3;
    this.outR = (o[1] - o[3] + o[5] - o[7]) * 0.3;

    const sh = this.shifter.process((o[0] + o[3] + o[5] + o[6]) * 0.25);
    this.shLp1 += this.shLpA * (sh - this.shLp1);
    this.shLp2 += this.shLpA * (this.shLp1 - this.shLp2);
    this.shHp += this.shHpA * (this.shLp2 - this.shHp);
    this.shState = this.shLp2 - this.shHp;
  }
}

// EHX Freeze-style sound retainer: captures the clean note and sustains it with overlapping
// randomized grains (no loop rhythm). Each capture adds a layer, so notes can be stacked.
const FRZ_LAYERS = 4, FRZ_GRAINS = 4;
class GrainFreeze {
  constructor() {
    const sr = sampleRate;
    this.ringLen = Math.round(0.6 * sr); this.ring = new Float32Array(this.ringLen); this.rw = 0;
    this.capLen = Math.round(0.4 * sr);
    this.layers = Array.from({ length: FRZ_LAYERS }, () => ({
      buf: new Float32Array(this.capLen + 2), on: false, gain: 0, target: 0,
      grains: Array.from({ length: FRZ_GRAINS }, () => ({ start: 0, len: 1, i: 0, rate: 1 })),
    }));
    this.move = 0.3; this.fadeInc = 1 / (0.8 * sr);
  }
  write(x) { this.ring[this.rw] = x; this.rw = this.rw + 1 === this.ringLen ? 0 : this.rw + 1; }
  spawn(g) {
    g.len = Math.round((0.1 + 0.12 * Math.random()) * sampleRate);
    g.rate = Math.pow(2, (Math.random() * 2 - 1) * this.move * 12 / 1200);
    g.start = Math.floor(Math.random() * Math.max(1, this.capLen - g.len * g.rate - 2));
    g.i = 0;
  }
  capture() {
    let layer = this.layers.find(l => !l.on);
    if (!layer) layer = this.layers.reduce((a, b) => (b.gain < a.gain ? b : a));
    let k = (this.rw - this.capLen + this.ringLen) % this.ringLen;
    for (let i = 0; i < this.capLen; i++) { layer.buf[i] = this.ring[k]; k = k + 1 === this.ringLen ? 0 : k + 1; }
    layer.on = true; layer.gain = 0; layer.target = 1;
    layer.grains.forEach((g, n) => { this.spawn(g); g.i = Math.floor(n * g.len / FRZ_GRAINS); });
  }
  release() { for (const l of this.layers) l.target = 0; }
  get active() { return this.layers.some(l => l.on && l.target > 0); }
  process() {
    let out = 0;
    for (const l of this.layers) {
      if (!l.on) continue;
      if (l.gain < l.target) l.gain = Math.min(l.target, l.gain + this.fadeInc);
      else if (l.gain > l.target) l.gain = Math.max(l.target, l.gain - this.fadeInc);
      if (l.gain === 0 && l.target === 0) { l.on = false; continue; }
      let s = 0;
      for (const g of l.grains) {
        const w = 0.5 - 0.5 * Math.cos(TAU * g.i / g.len);
        const pos = g.start + g.i * g.rate, idx = pos | 0, fr = pos - idx;
        s += w * (l.buf[idx] + (l.buf[idx + 1] - l.buf[idx]) * fr);
        if (++g.i >= g.len) this.spawn(g);
      }
      out += s * 0.5 * l.gain;
    }
    return out;
  }
}

function readFrac(buf, mask, w, delay) {
  const rp = w - delay;
  const i = Math.floor(rp), f = rp - i;
  const a = buf[i & mask];
  return a + (buf[(i + 1) & mask] - a) * f;
}

// Envelope noise gate for the drives: without it they turn room noise and speaker bleed into feedback between notes.
class Gate {
  constructor(atk, rel) {
    this.env = 0; this.envA = timeCoef(0.003); this.envR = timeCoef(0.05);
    this.g = 0; this.gA = timeCoef(atk); this.gR = timeCoef(rel);
    this.floor = 0.01; this.ratio = 1.5;
  }
  process(x) {
    const ax = Math.abs(x);
    this.env += (ax > this.env ? this.envA : this.envR) * (ax - this.env);
    const open = this.env > this.floor * this.ratio ? 1 : 0;
    this.g += (open > this.g ? this.gA : this.gR) * (open - this.g);
    return this.g;
  }
}

// EHX Pitch Fork+ style: two independent shifters (±3 octaves, detune in opposite directions) with Dry/Shift levels.
class PitchFork {
  constructor() {
    this.a = new PitchShifter(2, 50); this.b = new PitchShifter(0.5, 50);
    this.dry = 0.8; this.l1 = 0.7; this.l2 = 0; this.i1 = 12; this.i2 = -12; this.detune = 0;
  }
  update() {
    this.a.setRatio(Math.pow(2, (this.i1 + this.detune / 100) / 12));
    this.b.setRatio(Math.pow(2, (this.i2 - this.detune / 100) / 12));
  }
  process(x) {
    return x * this.dry + this.a.process(x) * this.l1 + this.b.process(x) * this.l2;
  }
}

// BOSS BD-2 Blues Driver style: low-trimmed input, two cascaded soft-clipping stages (the first asymmetric),
// mid push and a treble Tone control. Stays dynamic at low Gain.
class BluesDriver {
  constructor() {
    this.gate = new Gate(0.004, 0.08);
    this.hp = 0; this.hpA = onePoleCoef(160);
    this.dc = 0; this.dcA = onePoleCoef(30);
    this.mid = new Biquad().peaking(800, 0.7, 4); this.lp = new Biquad();
    this.level = 0.5; this.gain = 0.4; this.setTone(0.5);
  }
  setTone(v) { this.lp.lowpass(1200 * Math.pow(2, v * 2.5), 0.7); }
  process(x) {
    const g = this.gate.process(x);
    this.hp += this.hpA * (x - this.hp);
    let s = x - this.hp * 0.7;
    s = Math.tanh((2 + this.gain * this.gain * 60) * s + 0.15) - TANH_BD;
    s = Math.tanh(2.2 * s);
    this.dc += this.dcA * (s - this.dc); s -= this.dc;
    return this.lp.process(this.mid.process(s)) * g * this.level * 0.3;
  }
}

// JHS Cheese Ball (Lovetone Big Cheese) style fuzz. Modes: 0 bright and trashy (Tone bypassed),
// 1 mid-scooped, 2 mid-boosted, 3 gated, asymmetric and biting.
class CheeseBall {
  constructor() {
    this.gate = new Gate(0.002, 0.04);
    this.dc = 0; this.dcA = onePoleCoef(30);
    this.mid = new Biquad(); this.lp = new Biquad();
    this.volume = 0.5; this.gain = 0.6;
    this.setMode(1); this.setTone(0.5);
  }
  setMode(m) {
    this.mode = clamp(m | 0, 0, 3);
    const eq = [[1000, 1, 0], [750, 0.6, -12], [900, 0.8, 9], [1500, 0.9, 5]][this.mode];
    this.mid.peaking(eq[0], eq[1], eq[2]);
    this.modeGain = [0.6, 2, 0.35, 0.7][this.mode];
    this.gate.ratio = this.mode === 3 ? 4 : 1.5;
  }
  setTone(v) { this.lp.lowpass(700 * Math.pow(2, v * 3), 0.7); }
  process(x) {
    const g = this.gate.process(x);
    let s = Math.tanh((5 + this.gain * this.gain * 150) * x);
    s = this.mode === 3 ? clamp(s * 2.5, -0.6, 1) : Math.tanh(3 * s);
    this.dc += this.dcA * (s - this.dc); s -= this.dc;
    s = this.mid.process(s);
    if (this.mode !== 0) s = this.lp.process(s);
    return s * g * this.volume * 0.5 * this.modeGain;
  }
}

// Keeley Nocturne style reverb (Level/Decay/Tone/Modulation). Modes: 0 Nocturne (Halo-like modulated
// echoes blooming into a long hall), 1 Spring (dispersive "drip" into a short dark tank), 2 Plate.
class NocturneVerb {
  constructor() {
    const sr = sampleRate;
    this.hall = new HallShimmer();
    this.echo = new Float32Array(nextPow2(Math.ceil(0.5 * sr))); this.echoMask = this.echo.length - 1; this.echoW = 0;
    this.echoPh = 0; this.echoD = 0;
    this.chirp = [23, 29, 37, 43, 53, 61, 71, 83].map(n => new Allpass(Math.round(n * sr / 48000), 0.65));
    this.mode = 0; this.level = 0.5; this.decay = 0.5; this.tone = 0.5; this.mod = 0.3;
    this.outL = 0; this.outR = 0;
    this.update();
  }
  update() {
    const m = this.mode, d = this.decay;
    this.hall.setDecay(m === 0 ? 3 + d * 12 : m === 1 ? 0.8 + d * 2.5 : 1 + d * 6);
    this.hall.setDamp(m === 1 ? 1200 * Math.pow(2, this.tone * 2) : 1500 * Math.pow(2, this.tone * 3));
    this.hall.setMod(m === 1 ? 0.3 + this.mod : 0.5 + this.mod * 3.5);
  }
  process(x) {
    let s = x, e = 0;
    if (this.mode === 0) {
      this.echoPh += 0.3 / sampleRate; if (this.echoPh >= 1) this.echoPh -= 1;
      const ms = sampleRate / 1000;
      e = readFrac(this.echo, this.echoMask, this.echoW, (330 + 2 * this.mod * Math.sin(TAU * this.echoPh)) * ms);
      this.echo[this.echoW] = x + e * 0.45;
      this.echoW = (this.echoW + 1) & this.echoMask;
      s = x * 0.6 + e * 0.8;
    } else if (this.mode === 1) {
      for (const ap of this.chirp) s = ap.process(s);
    }
    this.hall.process(s * 0.8);
    const lv = this.level * 2;
    this.outL = (this.hall.outL + e * 0.25) * lv;
    this.outR = (this.hall.outR + e * 0.25) * lv;
  }
}

// BOSS RC-5 style rhythm guide: synthesized kit, 16-step (or 12-step triplet) patterns over a 4/4 bar.
// Letters: k kick, s snare, r rim, h closed hat, o open hat, c metronome click (accented on beat 1).
const DRUM_PATTERNS = [
  null,
  { steps: 16, c: "x...x...x...x..." },                                                        // Metronome
  { steps: 16, k: "x.......x.x.....", s: "....x.......x...", h: "x.x.x.x.x.x.x.x." },          // Rock
  { steps: 16, k: "x.....x...x.....", s: "....x.......x...", h: "xxxxxxxxxxxxxxxx" },          // Pop
  { steps: 16, k: "x.....x.x.......", r: "....x.......x...", h: "x...x...x...x..." },          // Ballad
  { steps: 16, k: "x..xx..xx..xx..x", r: "x..x..x...x..x..", h: "x.x.x.x.x.x.x.x." },          // Bossa nova
  { steps: 12, k: "x.....x.....", s: "...x.....x..", h: "x.xx.xx.xx.x" },                      // Shuffle
  { steps: 16, k: "x...x...x...x...", s: "....x.......x...", h: "x.o.x.o.x.o.x.o." },          // Electronic
];
class Drums {
  constructor() {
    this.pattern = 0; this.bpm = 100; this.level = 0.5;
    this.running = false; this.pos = 0; this.step = -1; this.barStart = false;
    this.kT = 1e9; this.sT = 1e9; this.rT = 1e9; this.hT = 1e9; this.hDec = 0.03; this.cT = 1e9; this.cHz = 1500;
    this.kPh = 0; this.sPh = 0; this.hp1 = 0; this.hp2 = 0; this.snHp = 0; this.rBp = new Biquad().bandpass(1700, 4);
  }
  get on() { return this.pattern > 0; }
  get barLen() { return Math.round(4 * 60 / this.bpm * sampleRate); }
  start() { this.running = true; this.pos = 0; this.step = -1; }
  stop() { this.running = false; }
  process() {
    this.barStart = false;
    const p = DRUM_PATTERNS[this.pattern];
    if (!this.running || !p) return 0;
    const bar = this.barLen;
    if (this.pos >= bar) this.pos = 0;
    if (this.pos === 0) this.barStart = true;
    const st = Math.floor(this.pos * p.steps / bar);
    if (st !== this.step) {
      this.step = st;
      if (p.k?.[st] === "x") this.kT = 0;
      if (p.s?.[st] === "x") this.sT = 0;
      if (p.r?.[st] === "x") this.rT = 0;
      if (p.h?.[st] === "x") { this.hT = 0; this.hDec = 0.03; }
      if (p.h?.[st] === "o") { this.hT = 0; this.hDec = 0.18; }
      if (p.c?.[st] === "x") { this.cT = 0; this.cHz = st === 0 ? 2000 : 1500; }
    }
    this.pos++;
    const sr = sampleRate, dt = 1 / sr;
    let y = 0;
    if (this.kT < 0.5) {
      const t = this.kT;
      this.kPh += (45 + 75 * Math.exp(-t / 0.03)) * dt;
      y += Math.sin(TAU * this.kPh) * Math.exp(-t / 0.25) * 0.9;
      this.kT += dt;
    }
    const noise = Math.random() * 2 - 1;
    if (this.sT < 0.4) {
      const t = this.sT;
      this.snHp += 0.15 * (noise - this.snHp);
      this.sPh += 185 * dt;
      y += ((noise - this.snHp) * Math.exp(-t / 0.12) * 0.5 + Math.sin(TAU * this.sPh) * Math.exp(-t / 0.06) * 0.35);
      this.sT += dt;
    }
    if (this.rT < 0.1) { y += this.rBp.process(noise + (this.rT < 0.001 ? 8 : 0)) * Math.exp(-this.rT / 0.02) * 0.6; this.rT += dt; }
    if (this.hT < 0.6) {
      this.hp1 += 0.6 * (noise - this.hp1);
      const hn = noise - this.hp1;
      this.hp2 += 0.6 * (hn - this.hp2);
      y += (hn - this.hp2) * Math.exp(-this.hT / this.hDec) * 0.35;
      this.hT += dt;
    }
    if (this.cT < 0.08) { y += Math.sin(TAU * this.cHz * this.cT) * Math.exp(-this.cT / 0.015) * 0.5; this.cT += dt; }
    return y * this.level * 0.4;
  }
}

// RC-5 style Loop Station with two tracks (A and B). Decay fades every pass (Frippertronics);
// Movement slowly drifts each loop's filter, pan and tape wobble. Without rhythm, A and B of different
// lengths drift against each other like Eno's tape loops; with rhythm, recording is quantized to bars.
const LOOP_MAX_SEC = 30;
class LoopSlot {
  constructor() {
    const n = Math.round(LOOP_MAX_SEC * sampleRate);
    this.buf = new Float32Array(n); this.undo = new Float32Array(n);
    this.len = 0; this.pos = 0; this.rec = false; this.play = false; this.od = false; this.touched = false;
    this.arm = null; this.countIn = false; this.closeAt = 0; this.canUndo = false; this.canRedo = false;
    this.gain = 0; this.gA = timeCoef(0.02);
    this.wow = new Float32Array(1024); this.wowW = 0; this.wowPh = Math.random();
    this.lp = 0; this.lpA = 1; this.tick = 0;
    this.w1 = Math.random(); this.w2 = Math.random(); this.t1 = this.w1; this.t2 = this.w2;
    this.wanderA = timeCoef(2.5); this.nextWander = 0;
  }
  startRec() { this.rec = true; this.pos = 0; this.play = false; this.od = false; this.arm = null; this.closeAt = 0; }
  finishRec() {
    this.rec = false;
    this.len = Math.max(1, this.pos);
    const xf = Math.min(Math.round(0.005 * sampleRate), this.len >> 2);
    for (let i = 0; i < xf; i++) { const g = i / xf; this.buf[i] *= g; this.buf[this.len - 1 - i] *= g; }
    this.pos = 0; this.play = true; this.od = false; this.touched = true; this.closeAt = 0;
    this.canUndo = false; this.canRedo = false;
  }
  startOverdub() {
    this.undo.set(this.buf.subarray(0, this.len));
    this.od = true; this.touched = true; this.canUndo = true; this.canRedo = false;
  }
  swapUndo() {
    const b = this.buf; this.buf = this.undo; this.undo = b;
    this.od = false; this.touched = true;
    const u = this.canUndo; this.canUndo = this.canRedo; this.canRedo = u;
  }
}
class Looper {
  constructor() {
    this.slots = [new LoopSlot(), new LoopSlot()];
    this.drums = new Drums();
    this.level = 0.8; this.decay = 0; this.move = 0; this.autoRec = false;
    this.outL = 0; this.outR = 0;
    this.saveQueue = [];
    this.wasSounding = true;
  }
  get busy() { return this.slots.some(s => s.rec || s.play || s.arm); }
  // With rhythm on, actions wait for the next bar; the first one starts the drums with a one-bar count-in.
  armBar(s, what) {
    if (!this.drums.running) { this.drums.start(); s.countIn = what === "rec"; }
    s.arm = what;
  }
  command(cmd, k, data) {
    const s = this.slots[k], d = this.drums;
    if (!s) return;
    if (cmd === "loopRec") {
      if (s.arm) s.arm = null;
      else if (s.rec) {
        if (d.on && d.running) {
          // Quantize: round to the nearest bar (at least one), keep recording until it ends.
          const bar = d.barLen, bars = Math.max(1, Math.round(s.pos / bar));
          s.closeAt = Math.min(bars * bar, s.buf.length);
          if (s.pos >= s.closeAt) { s.pos = s.closeAt; s.finishRec(); }
        } else s.finishRec();
      } else if (s.len === 0) {
        if (d.on) this.armBar(s, "rec");
        else if (this.autoRec) s.arm = "sound";
        else s.startRec();
      } else if (!s.play) { s.play = true; s.pos = 0; s.startOverdub(); }
      else if (s.od) s.od = false;
      else s.startOverdub();
    } else if (cmd === "loopPlay") {
      if (s.arm) s.arm = null;
      else if (s.rec) s.finishRec();
      else if (s.len > 0) {
        if (s.play) { s.play = false; s.od = false; }
        else if (d.on && this.busy) this.armBar(s, "play");
        else { if (d.on) d.start(); s.play = true; s.pos = 0; }
      }
    } else if (cmd === "loopUndo") {
      if (!s.rec && (s.canUndo || s.canRedo)) s.swapUndo();
    } else if (cmd === "loopClear") {
      s.len = 0; s.pos = 0; s.rec = false; s.play = false; s.od = false; s.arm = null;
      s.touched = false; s.gain = 0; s.canUndo = false; s.canRedo = false;
    } else if (cmd === "loopLoad" && data instanceof Float32Array && !s.rec) {
      const n = Math.min(data.length, s.buf.length);
      s.buf.set(data.subarray(0, n)); s.len = n; s.pos = 0; s.play = false; s.od = false; s.arm = null;
      s.touched = false; s.canUndo = false; s.canRedo = false;
    }
    if (!this.busy) d.stop();
    // Persist after a recording/overdub ends or the loop stops (Decay rewrites the buffer while playing).
    if (s.touched && !s.rec && !s.od && s.len > 0) { s.touched = false; this.saveQueue.push(k); }
  }
  process(x, sounding) {
    const sr = sampleRate, mv = this.move, d = this.drums;
    const pass = 1 - this.decay * 0.5;
    const drum = d.process();
    const bar = d.barStart;
    const onset = sounding && !this.wasSounding;
    this.wasSounding = sounding;
    let L = 0, R = 0;
    for (let k = 0; k < 2; k++) {
      const s = this.slots[k];
      if (s.arm === "sound" && onset) s.startRec();
      // Rhythm switched off while waiting for the bar: act right away.
      const go = bar || !d.on;
      if (go && s.arm === "rec") { if (s.countIn && d.on) s.countIn = false; else s.startRec(); }
      if (go && s.arm === "play") { s.arm = null; s.play = true; s.pos = 0; }
      if (s.rec) {
        s.buf[s.pos++] = x;
        if ((s.closeAt && s.pos >= s.closeAt) || s.pos >= s.buf.length) {
          s.finishRec(); s.touched = false; this.saveQueue.push(k);
        }
        continue;
      }
      if (s.len === 0) continue;
      s.gain += s.gA * ((s.play ? 1 : 0) - s.gain);
      if (!s.play && s.gain < 1e-4) continue;
      let y = s.buf[s.pos];
      if (s.play) {
        if (s.od) s.buf[s.pos] = y * pass + x;
        else if (pass < 1) { s.buf[s.pos] = y * pass; s.touched = true; }
        if (++s.pos >= s.len) s.pos = 0;
      }
      if (mv > 0) {
        if (--s.nextWander <= 0) { s.nextWander = (2 + 4 * Math.random()) * sr; s.t1 = Math.random(); s.t2 = Math.random(); }
        s.w1 += s.wanderA * (s.t1 - s.w1); s.w2 += s.wanderA * (s.t2 - s.w2);
        // Tape wobble: slowly modulated short delay (\u00b11 ms at full Movement).
        s.wowPh += 0.35 / sr; if (s.wowPh >= 1) s.wowPh -= 1;
        s.wow[s.wowW] = y;
        y = readFrac(s.wow, 1023, s.wowW, sr * 0.0015 * (1 + mv * 0.7 * Math.sin(TAU * s.wowPh)));
        s.wowW = (s.wowW + 1) & 1023;
        if ((s.tick++ & 63) === 0) s.lpA = onePoleCoef(12000 * Math.pow(2, -mv * 4 * s.w1));
        s.lp += s.lpA * (y - s.lp);
        y = s.lp;
      }
      y *= s.gain;
      const pan = mv * (s.w2 - 0.5) * 1.6;
      L += y * (1 - pan * 0.5); R += y * (1 + pan * 0.5);
    }
    this.outL = L * this.level + drum; this.outR = R * this.level + drum;
  }
}

// BOSS DD-8 style delay (E.Level / F.Back / D.Time). Modes: 0 Standard, 1 Analog, 2 Tape, 3 Warm, 4 Mod,
// 5 Reverse, 6 Shimmer, 7 +RV, 8 Warp, 9 GLT. Holding the switch swells Warp and stutters GLT.
class DD8 {
  constructor() {
    const sr = sampleRate;
    this.buf = new Float32Array(nextPow2(Math.ceil(4.2 * sr))); this.mask = this.buf.length - 1; this.w = 0;
    this.mode = 0; this.level = 0.45; this.fb = 0.4; this.time = 400; this.hold = false; this.wasGlt = false;
    this.cur = this.time * sr / 1000; this.curA = timeCoef(0.15);
    this.lp1 = 0; this.lp2 = 0; this.hp = 0;
    this.aAnalog = onePoleCoef(2500); this.aTape = onePoleCoef(4500); this.aWarm = onePoleCoef(3000); this.aHp = onePoleCoef(120);
    this.lfo = 0; this.lfo2 = 0; this.revPh = 0;
    this.shift = new PitchShifter(2, 60);
    this.hall = new HallShimmer(); this.hall.setDecay(2.5);
    this.warp = 0; this.warpA = timeCoef(0.6);
    this.outL = 0; this.outR = 0;
  }
  process(x) {
    const sr = sampleRate, m = this.mode, ms = sr / 1000, buf = this.buf, mask = this.mask, w = this.w;
    const glt = m === 9 && this.hold;
    let target = this.time * ms;
    if (glt) target = Math.max(20 * ms, target / 4);
    // GLT jumps between normal and stutter length instead of gliding (no pitch swoop).
    if (glt !== this.wasGlt) { this.cur = target; this.wasGlt = glt; }
    else this.cur += this.curA * (target - this.cur);
    this.warp += this.warpA * ((m === 8 && this.hold ? 1 : 0) - this.warp);
    let fb = this.fb, lvl = this.level * 1.2;
    if (m === 8) { fb += (0.97 - fb) * this.warp; lvl *= 1 + 0.8 * this.warp; }
    if (glt) fb = 1;

    this.lfo += (m === 2 ? 0.6 : m === 4 ? 0.9 : 0.4) / sr; if (this.lfo >= 1) this.lfo -= 1;
    const s1 = Math.sin(TAU * this.lfo);
    let d = this.cur, dR = d;
    if (m === 1) d *= 1 + 0.002 * s1;
    else if (m === 2) {
      this.lfo2 += 6 / sr; if (this.lfo2 >= 1) this.lfo2 -= 1;
      d *= 1 + 0.0025 * s1 + 0.0006 * Math.sin(TAU * this.lfo2);
    } else if (m === 4) { dR = d - 2.5 * ms * s1; d += 2.5 * ms * s1; }
    else if (m === 8) d += 1.5 * ms * s1 * (0.3 + this.warp);
    if (m !== 4) dR = d;

    let y;
    if (m === 5) {
      // Reverse: two backward-reading taps over 2x the delay time, sine-windowed half a period apart.
      this.revPh += 1 / Math.max(1, d); if (this.revPh >= 1) this.revPh -= 1;
      const p1 = this.revPh, p2 = p1 >= 0.5 ? p1 - 0.5 : p1 + 0.5;
      y = readFrac(buf, mask, w, 2 * d * p1 + 1) * Math.sin(Math.PI * p1) + readFrac(buf, mask, w, 2 * d * p2 + 1) * Math.sin(Math.PI * p2);
    } else if (m === 9 && !glt) {
      y = readFrac(buf, mask, w, d) * 0.8 + readFrac(buf, mask, w, d * 0.75) * 0.45;
    } else y = readFrac(buf, mask, w, d);
    const yR = m === 4 ? readFrac(buf, mask, w, dR) : 0;

    let c = y;
    if (m === 1) {
      this.lp1 += this.aAnalog * (c - this.lp1); this.lp2 += this.aAnalog * (this.lp1 - this.lp2);
      c = Math.tanh(1.5 * this.lp2) / 1.5;
      this.hp += this.aHp * (c - this.hp); c -= this.hp;
    } else if (m === 2) {
      this.lp1 += this.aTape * (c - this.lp1); c = Math.tanh(1.2 * this.lp1) / 1.2;
    } else if (m === 3) {
      this.lp1 += this.aWarm * (c - this.lp1); this.lp2 += this.aWarm * (this.lp1 - this.lp2); c = this.lp2;
    }
    // Shimmer: each repeat is shifted up an octave, so the tail climbs.
    const fbSig = m === 6 ? this.shift.process(c) : c;
    buf[w] = softClip((glt ? 0 : x) + fbSig * fb);
    this.w = (w + 1) & mask;

    const wetL = m === 6 ? c * 0.8 + fbSig * 0.4 : c, wetR = m === 4 ? yR : wetL;
    let L = wetL * lvl, R = wetR * lvl;
    if (m === 7) {
      this.hall.process(x * 0.3 + c * 0.5);
      L += this.hall.outL * lvl * 1.5; R += this.hall.outR * lvl * 1.5;
    }
    // Wet only: the caller keeps the (possibly stereo) dry signal.
    this.outL = L; this.outR = R;
  }
}

// EHX Nano POG style: dry, one octave down and one octave up (polyphonic, no pitch tracking).
class Pog {
  constructor() {
    this.sub = new PitchShifter(0.5, 70); this.up = new PitchShifter(2, 35);
    this.subLp = 0; this.subLpA = onePoleCoef(1800);
    this.dry = 1; this.subLevel = 0.6; this.upLevel = 0.5;
  }
  process(x) {
    // Low-pass on the sub hides the grain buzz of the long shifter window.
    this.subLp += this.subLpA * (this.sub.process(x) - this.subLp);
    return x * this.dry + this.subLp * this.subLevel * 1.3 + this.up.process(x) * this.upLevel;
  }
}

// BOSS SY-200 style Strings/Organ built from the flute itself instead of tracked oscillators (no wrong
// notes): level-normalized, octave-layered, waveshaped, then spread as a string section or a rotary.
const SY_TYPES = [
  { uni: 1, down: 0.3, up: 0, drive: 2.6, rel: 0.6, chorus: 1.3, rot: 0 },      // Strings
  { uni: 0.4, down: 1, up: 0, drive: 3, rel: 1.0, chorus: 1.0, rot: 0 },        // Low strings
  { uni: 1, down: 0.7, up: 0.45, drive: 0, rel: 0.15, chorus: 0, rot: 0.8 },    // Organ (slow rotary)
  { uni: 1, down: 0.5, up: 0.6, drive: 0.8, rel: 0.12, chorus: 0, rot: 6.2 },   // Rotary organ (fast)
];
class SyVoice {
  constructor() {
    const sr = sampleRate;
    this.env = 0; this.envA = timeCoef(0.015); this.envR = timeCoef(0.08);
    this.swell = 0; this.floor = 0.01;
    this.down = new PitchShifter(0.5, 60); this.up = new PitchShifter(2, 40);
    this.lp1 = new Biquad(); this.lp2 = new Biquad();
    this.dc = 0; this.dcA = onePoleCoef(60);
    this.cho = new Float32Array(nextPow2(Math.ceil(0.04 * sr))); this.choMask = this.cho.length - 1; this.choW = 0;
    this.choPh = [0, 2.1, 4.2]; this.choInc = [0.43, 0.61, 0.79].map(hz => TAU * hz / sr);
    this.rotPh = 0;
    this.level = 0.7; this.dry = 0.8;
    this.outL = 0; this.outR = 0;
    this.setType(0); this.setAttack(0.35); this.setTone(0.6);
  }
  setType(t) {
    this.cfg = SY_TYPES[clamp(t | 0, 0, SY_TYPES.length - 1)];
    this.relA = timeCoef(this.cfg.rel / 3);
  }
  // Never faster than the level follower, or the normalization overshoots on note onsets.
  setAttack(v) { this.atkA = timeCoef((0.03 + v * 1.5) / 3); }
  setTone(v) {
    const fc = 800 * Math.pow(2, v * 3.3);
    this.lp1.lowpass(fc, 0.7); this.lp2.lowpass(fc, 0.7);
  }
  process(x) {
    const c = this.cfg, ms = sampleRate / 1000, ax = Math.abs(x);
    this.env += (ax > this.env ? this.envA : this.envR) * (ax - this.env);
    const target = this.env > this.floor ? this.env : 0;
    this.swell += (target > this.swell ? this.atkA : this.relA) * (target - this.swell);
    // Normalizing keeps the timbre constant across dynamics; the swell envelope restores the level.
    const n = x / Math.max(this.env, this.floor) * 0.35;
    let s = n * c.uni + this.down.process(n) * c.down + this.up.process(n) * c.up;
    if (c.drive > 0) {
      s = Math.tanh(c.drive * s + 0.3) - TANH_BIAS;
      this.dc += this.dcA * (s - this.dc); s -= this.dc;
    }
    s = this.lp2.process(this.lp1.process(s)) * this.swell * 3;
    const cho = this.cho, mm = this.choMask;
    cho[this.choW] = s;
    let L = s, R = s;
    if (c.chorus) {
      const dep = c.chorus * ms, t = [];
      for (let k = 0; k < 3; k++) {
        let p = this.choPh[k] + this.choInc[k]; if (p > TAU) p -= TAU; this.choPh[k] = p;
        t.push(readFrac(cho, mm, this.choW, (11 + 6 * k) * ms + dep * Math.sin(p)));
      }
      L = (t[0] + t[1] * 0.7) * 0.6; R = (t[2] + t[1] * 0.7) * 0.6;
    } else if (c.rot) {
      // Leslie: horn doppler (modulated delay) plus amplitude panning, opposite on each side.
      this.rotPh += c.rot / sampleRate; if (this.rotPh >= 1) this.rotPh -= 1;
      const sn = Math.sin(TAU * this.rotPh);
      const tl = readFrac(cho, mm, this.choW, (1 + 0.5 * sn) * ms);
      const tr = readFrac(cho, mm, this.choW, (1 - 0.5 * sn) * ms);
      L = tl * (1 + 0.35 * sn) * 0.8; R = tr * (1 - 0.35 * sn) * 0.8;
    }
    this.choW = (this.choW + 1) & mm;
    this.outL = x * this.dry + L * this.level;
    this.outR = x * this.dry + R * this.level;
  }
}

// Digitech RP55-style patches: each one is a chain of drive → wah → pitch → modulation → delay → reverb.
// modHz/modMs: base LFO rate and modulation depth (scaled by the Speed/Intensity knobs); delay in ms.
const MFX_PATCHES = [
  { pitch: "fifth", delay: 380, fb: 0.4, verb: 0.25 },                                     // Acoustic 5th
  { drive: 0.3, mod: "chorus", modHz: 0.8, modMs: 2, delay: "triplet", fb: 0.45 },          // Triplet Chunk
  { mod: "deep", modHz: 0.35, modMs: 6, delay: 300, fb: 0.55, verb: 0.3 },                  // 20 Fathoms
  { pitch: "steel", modHz: 0.7, delay: 260, fb: 0.25 },                                     // Pedal Steel
  { drive: 0.8, mod: "flange", modHz: 0.25, modMs: 2.5, delay: 320, fb: 0.3 },              // Power Flange
  { drive: 0.35, mod: "phase", modHz: 0.3 },                                                // Crunchy Phase
  { mod: "chorus", modHz: 0.6, modMs: 1.5, delay: 110, fb: 0.3, verb: 0.5, shimmer: 0.35 }, // Acoustic Chorus
  { wah: true, modHz: 1.5, delay: 340, fb: 0.35 },                                          // Otto Wah
  { pitch: "whammy", modHz: 4, delay: 250, fb: 0.3 },                                       // Whammy Time
  { drive: 1 },                                                                             // Fuzz
];
const WHAMMY_STEPS = [0, 12, 7, -12, 5, 19, -5, 24];
class MultiFx {
  constructor() {
    const sr = sampleRate;
    this.mix = 0.8; this.depth = 0.5; this.rate = 0.5; this.echo = 0.3;
    this.env = 0; this.envA = timeCoef(0.003); this.envR = timeCoef(0.05);
    this.gateG = 0; this.gateA = timeCoef(0.004); this.gateR = timeCoef(0.06); this.floor = 0.01;
    this.tone1 = 0; this.tone2 = 0; this.toneA = onePoleCoef(3200);
    this.ic1 = 0; this.ic2 = 0;
    this.shifter = new PitchShifter(1.5, 45);
    this.bend = 0; this.bendA = timeCoef(0.25); this.semis = 0; this.semiTarget = 0; this.semiA = timeCoef(0.015); this.shCount = 0;
    this.mod = new Float32Array(nextPow2(Math.ceil(0.04 * sr))); this.modMask = this.mod.length - 1; this.modW = 0;
    this.flFb = 0;
    this.ap = new Float32Array(12); this.phFb = 0;
    this.lfo = 0; this.lfo2 = 0;
    this.dl = new Float32Array(nextPow2(Math.ceil(2 * sr))); this.dlMask = this.dl.length - 1; this.dlW = 0;
    this.hall = new HallShimmer(); this.hall.setDecay(4);
    this.outL = 0; this.outR = 0;
    this.setType(6);
  }
  setType(t) {
    this.type = clamp(t | 0, 0, MFX_PATCHES.length - 1);
    this.p = MFX_PATCHES[this.type];
    this.hall.shimmer = this.p.shimmer || 0;
    this.semis = 0; this.semiTarget = 0; this.bend = 0;
    this.shifter.setRatio(1);
  }
  noteOn() {
    const p = this.p;
    // Pedal Steel: every new note slides in from below (sometimes above), like a steel bar.
    if (p.pitch === "steel") this.bend = (Math.random() < 0.75 ? -1 : 1) * (1.5 + 2 * Math.random()) * (0.2 + 1.6 * this.depth);
    // Crunchy Phase: the slow sweep restarts on each note, so it only "blooms" on sustained notes.
    if (p.mod === "phase") this.lfo = 0;
  }
  process(x) {
    const p = this.p, sr = sampleRate;
    const depthF = 0.2 + 1.6 * this.depth, rateF = Math.pow(2, (this.rate - 0.5) * 3);
    const lfoInc = (p.modHz || 0.5) * rateF / sr;
    this.lfo += lfoInc; if (this.lfo >= 1) this.lfo -= 1;
    const ax = Math.abs(x);
    this.env += (ax > this.env ? this.envA : this.envR) * (ax - this.env);
    let y = x;

    if (p.drive) {
      // Noise gate first: distortion otherwise amplifies room noise and speaker bleed into feedback.
      const open = this.env > this.floor * 1.5 ? 1 : 0;
      this.gateG += (open > this.gateG ? this.gateA : this.gateR) * (open - this.gateG);
      const d = clamp(p.drive * depthF, 0, 2), g = 1 + 30 * d;
      const dist = Math.tanh(g * y) * 0.3 / Math.tanh(g * 0.3);
      this.tone1 += this.toneA * (dist - this.tone1); this.tone2 += this.toneA * (this.tone1 - this.tone2);
      const k = Math.min(1, d * 1.5);
      y = (y * (1 - k) + this.tone2 * k) * this.gateG;
    }

    if (p.wah) {
      const s = 0.5 - 0.5 * Math.cos(TAU * this.lfo);
      const fc = 400 * Math.pow(2, s * 2.5 * Math.min(depthF, 1.4));
      const g = Math.tan(Math.PI * fc / sr), k = 1 / 5;
      const a1 = 1 / (1 + g * (g + k)), a2 = g * a1, a3 = g * a2;
      const v3 = y - this.ic2, v1 = a1 * this.ic1 + a2 * v3, v2 = this.ic2 + a2 * this.ic1 + a3 * v3;
      this.ic1 = 2 * v1 - this.ic1; this.ic2 = 2 * v2 - this.ic2;
      y = v1 * k * 1.6 + v2 * 0.25;
    }

    if (p.pitch === "fifth") {
      this.lfo2 += 0.4 / sr; if (this.lfo2 >= 1) this.lfo2 -= 1;
      this.shifter.setRatio(1.5 * (1 + 0.003 * depthF * Math.sin(TAU * this.lfo2)));
      y = y * 0.8 + this.shifter.process(y) * 0.45 * depthF;
    } else if (p.pitch === "steel") {
      this.bend -= this.bendA * rateF * this.bend;
      const wobble = 0.25 * depthF * Math.sin(TAU * this.lfo);
      this.shifter.setRatio(Math.pow(2, (this.bend + wobble) / 12));
      y = this.shifter.process(y) * 0.85 + y * 0.15;
    } else if (p.pitch === "whammy") {
      if (--this.shCount <= 0) {
        this.shCount = Math.round(sr / ((p.modHz || 4) * rateF));
        this.semiTarget = WHAMMY_STEPS[Math.floor(Math.random() * WHAMMY_STEPS.length)];
      }
      this.semis += this.semiA * (this.semiTarget - this.semis);
      this.shifter.setRatio(Math.pow(2, this.semis * Math.min(depthF, 1.2) / 12));
      y = this.shifter.process(y) * 0.85 + y * 0.15;
    }

    let L = y, R = y;
    const ms = sr / 1000, mod = this.mod, mm = this.modMask;
    if (p.mod === "chorus") {
      mod[this.modW] = y;
      const dep = p.modMs * depthF * ms, ph = TAU * this.lfo;
      const tl = readFrac(mod, mm, this.modW, 7 * ms + dep * (1 + Math.sin(ph)) * 0.5);
      const tr = readFrac(mod, mm, this.modW, 7 * ms + dep * (1 + Math.cos(ph)) * 0.5);
      L = (y + tl) * 0.7; R = (y + tr) * 0.7;
    } else if (p.mod === "deep") {
      mod[this.modW] = y;
      const dep = p.modMs * depthF * ms, ph = TAU * this.lfo;
      const t0 = readFrac(mod, mm, this.modW, 15 * ms + dep * (1 + Math.sin(ph)) * 0.5);
      const t1 = readFrac(mod, mm, this.modW, 15 * ms + dep * (1 + Math.sin(ph + 2.1)) * 0.5);
      const t2 = readFrac(mod, mm, this.modW, 15 * ms + dep * (1 + Math.sin(ph + 4.2)) * 0.5);
      L = y * 0.5 + (t0 + t1 * 0.6) * 0.55; R = y * 0.5 + (t2 + t1 * 0.6) * 0.55;
    } else if (p.mod === "flange") {
      const dep = p.modMs * Math.min(depthF, 1.4) * ms, ph = TAU * this.lfo;
      mod[this.modW] = softClip(y + this.flFb * 0.7);
      const tl = readFrac(mod, mm, this.modW, 0.4 * ms + dep * (1 + Math.sin(ph)) * 0.5);
      const tr = readFrac(mod, mm, this.modW, 0.4 * ms + dep * (1 - Math.sin(ph)) * 0.5);
      this.flFb = tl;
      L = (y + tl) * 0.45; R = (y + tr) * 0.45;
    } else if (p.mod === "phase") {
      // Triangle sweep 200 Hz → ~3 kHz over six first-order allpasses with feedback.
      const tri = this.lfo < 0.5 ? this.lfo * 2 : 2 - this.lfo * 2;
      const fc = 200 * Math.pow(2, tri * 4 * Math.min(depthF, 1.2));
      const tn = Math.tan(Math.PI * fc / sr), a = (tn - 1) / (tn + 1), ap = this.ap;
      let s = y + this.phFb * 0.5;
      for (let k = 0; k < 12; k += 2) {
        const o = a * s + ap[k] - a * ap[k + 1];
        ap[k] = s; ap[k + 1] = o; s = o;
      }
      this.phFb = s;
      L = (y + s) * 0.6; R = (y - s * 0.6) * 0.6;
    }
    this.modW = (this.modW + 1) & mm;

    if (p.delay) {
      const ms2 = p.delay === "triplet" ? (60000 / (80 + 80 * this.rate)) * 2 / 3 : p.delay;
      const dA = readFrac(this.dl, this.dlMask, this.dlW, ms2 * ms);
      const dB = readFrac(this.dl, this.dlMask, this.dlW, ms2 * 1.5 * ms);
      this.dl[this.dlW] = softClip((L + R) * 0.5 + dA * p.fb);
      this.dlW = (this.dlW + 1) & this.dlMask;
      L += dA * this.echo; R += dB * this.echo * 0.8;
    }
    if (p.verb) {
      this.hall.process((L + R) * 0.5 * p.verb);
      L += this.hall.outL * 1.5; R += this.hall.outR * 1.5;
    }

    this.outL = x * (1 - this.mix) + L * this.mix;
    this.outR = x * (1 - this.mix) + R * this.mix;
  }
}

// YIN on a decimated (~24 kHz) anti-aliased stream; analysis every 256 decimated samples (~10 ms).
class YinTracker {
  constructor() {
    this.dec = sampleRate >= 88000 ? 4 : sampleRate >= 44000 ? 2 : 1;
    this.sr = sampleRate / this.dec;
    this.aa = new Biquad().lowpass(Math.min(4000, this.sr * 0.45), 0.7);
    this.W = 512; this.hop = 256;
    this.minTau = Math.max(2, Math.floor(this.sr / 2300));
    this.maxTau = Math.ceil(this.sr / 240);
    this.N = this.W + this.maxTau + 2;
    this.ring = new Float32Array(this.N); this.frame = new Float32Array(this.N);
    this.d = new Float32Array(this.maxTau + 2);
    this.ri = 0; this.decCount = 0; this.hopCount = 0; this.filled = 0;
    this.hz = 0; this.conf = 0; this.rms = 0;
  }
  push(x) {
    const y = this.aa.process(x);
    if (++this.decCount < this.dec) return false;
    this.decCount = 0;
    this.ring[this.ri] = y;
    this.ri = this.ri + 1 === this.N ? 0 : this.ri + 1;
    if (this.filled < this.N) this.filled++;
    if (++this.hopCount < this.hop) return false;
    this.hopCount = 0;
    if (this.filled < this.N) return false;
    this.analyze();
    return true;
  }
  analyze() {
    const N = this.N, W = this.W, f = this.frame, d = this.d, maxT = this.maxTau;
    let k = this.ri;
    for (let i = 0; i < N; i++) { f[i] = this.ring[k]; k = k + 1 === N ? 0 : k + 1; }
    let e = 0;
    for (let i = 0; i < W; i++) e += f[i] * f[i];
    this.rms = Math.sqrt(e / W);

    d[0] = 1;
    let run = 0;
    for (let tau = 1; tau <= maxT; tau++) {
      let s = 0;
      for (let j = 0; j < W; j++) { const df = f[j] - f[j + tau]; s += df * df; }
      run += s;
      d[tau] = run > 0 ? s * tau / run : 1;
    }
    let found = -1;
    for (let tau = this.minTau; tau < maxT; tau++) {
      if (d[tau] < YIN_THRESHOLD) {
        while (tau + 1 < maxT && d[tau + 1] < d[tau]) tau++;
        found = tau;
        break;
      }
    }
    if (found < 0) { this.hz = 0; this.conf = 0; return; }
    const a = d[found - 1], b = d[found], c = d[found + 1];
    const den = a - 2 * b + c;
    const shift = den !== 0 ? clamp(0.5 * (a - c) / den, -1, 1) : 0;
    this.hz = this.sr / (found + shift);
    this.conf = 1 - b;
    // Reject subharmonic locks (e.g. a pure 2.75 kHz feedback tone read as 1.38 kHz):
    // a real flute note carries a strong fundamental, a phantom one carries none.
    const coeff = 2 * Math.cos(TAU * this.hz / this.sr);
    let s1 = 0, s2 = 0;
    for (let j = 0; j < W; j++) { const s0 = f[j] + coeff * s1 - s2; s2 = s1; s1 = s0; }
    const fundPow = (s1 * s1 + s2 * s2 - coeff * s1 * s2) * 2 / (W * W);
    if (e > 0 && fundPow / (e / W) < 0.1) { this.hz = 0; this.conf = 0; }
  }
}

class MicDelayProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.outVol = 0.8;
    this.inGain = 1.0;
    this.delayMs = 220;
    this.gate = 0.02;

    this.maxDelaySec = 5;
    this.buf = new Float32Array(Math.floor(sampleRate * this.maxDelaySec));
    this.w = 0;
    this.curDelay = this.delayMs * 0.001 * sampleRate;
    this.delayA = timeCoef(0.08);

    // Mix targets (t) and per-block smoothed values (m) to avoid zipper noise.
    this.t = { dry: 0, wet: 0, fb: 0.35, cres: 0, space: 0, frz: 0, h1: 0, h2: 0, mfx: 0, pog: 0, sy: 0, fork: 0, bd: 0, cb: 0, noc: 0, loop: 0, dd: 0 };
    this.m = { dry: 0, wet: 0, fb: 0.35, cres: 0, space: 0, frz: 0, h1: 0, h2: 0, mfx: 0, pog: 0, sy: 0, fork: 0, bd: 0, cb: 0, noc: 0, loop: 0, dd: 0 };
    this.trackGate = dbToLin(-36);

    this.lvl = 0; this.lvlA = timeCoef(0.012);
    this.inOn = false; this.offSamples = 0;

    this.yin = new YinTracker();
    this.noteHz = 0; this.cand = 0; this.candCount = 0; this.unvoiced = 0;
    this.noteHist = new Float32Array(16); this.noteTime = new Float64Array(16);

    this.hall = new HallShimmer();
    this.frz = new GrainFreeze(); this.frzNotes = []; this.pendingGrainFreeze = false;
    this.h1 = new PitchShifter(0.5, 40); this.h2 = new PitchShifter(1.5, 40);
    this.mfx = new MultiFx();
    this.pog = new Pog();
    this.sy = new SyVoice();
    this.fork = new PitchFork(); this.bd = new BluesDriver(); this.cb = new CheeseBall(); this.noc = new NocturneVerb();
    this.loop = new Looper();
    this.dd = new DD8();
    // Crescendo: per-note auto swell (TC Crescendo style).
    this.cresMs = 0; this.cresRatio = 2; this.cres = 1; this.cresDuck = false; this.cresRefr = 0; this.cresNoteTrig = false;
    this.cFast = 0; this.cSlow = 0;
    this.cFastA = timeCoef(0.002); this.cFastR = timeCoef(0.03); this.cSlowA = timeCoef(0.12);
    this.blocks = 0;

    this.port.onmessage = (e) => {
      const p = e.data || {};
      if (typeof p.outVol === "number") this.outVol = clamp(p.outVol, 0, 1);
      if (typeof p.inGain === "number") this.inGain = clamp(p.inGain, 0.5, 8);
      if (typeof p.delayMs === "number") this.delayMs = clamp(p.delayMs, 1, this.maxDelaySec * 1000);
      if (typeof p.feedback === "number") this.t.fb = clamp(p.feedback, 0, 0.95);
      if (typeof p.wet === "number") this.t.wet = clamp(p.wet, 0, 1);
      if (typeof p.dry === "number") this.t.dry = clamp(p.dry, 0, 1);
      if (typeof p.gate === "number") this.gate = clamp(p.gate, 0, 0.2);
      if (typeof p.trackGate === "number") this.trackGate = dbToLin(clamp(p.trackGate, -80, 0));
      if (typeof p.spaceMix === "number") this.t.space = clamp(p.spaceMix, 0, 1);
      if (typeof p.spaceDecay === "number") this.hall.setDecay(clamp(p.spaceDecay, 0.5, 20));
      if (typeof p.shimmer2 === "number") this.hall.shimmer = clamp(p.shimmer2, 0, 0.8);
      if (typeof p.hold === "number") this.hall.hold = p.hold > 0;
      if (typeof p.cresMs === "number") { this.cresMs = clamp(p.cresMs, 0, 4000); this.t.cres = this.cresMs > 0 ? 1 : 0; }
      if (typeof p.cresSens === "number") this.cresRatio = 3 - 1.6 * clamp(p.cresSens, 0, 1);
      if (typeof p.frzLevel === "number") this.t.frz = clamp(p.frzLevel, 0, 1);
      if (typeof p.frzMove === "number") this.frz.move = clamp(p.frzMove, 0, 1);
      if (typeof p.frzFade === "number") this.frz.fadeInc = 1 / (clamp(p.frzFade, 0.02, 5) * sampleRate);
      if (p.cmd === "frz") this.pendingGrainFreeze = true;
      if (p.cmd === "frzClear") this.frz.release();
      if (typeof p.h1Mix === "number") this.t.h1 = clamp(p.h1Mix, 0, 1);
      if (typeof p.h2Mix === "number") this.t.h2 = clamp(p.h2Mix, 0, 1);
      if (typeof p.h1Int === "number") this.h1.setRatio(Math.pow(2, clamp(p.h1Int, -24, 24) / 12));
      if (typeof p.h2Int === "number") this.h2.setRatio(Math.pow(2, clamp(p.h2Int, -24, 24) / 12));
      if (typeof p.mfxOn === "number") this.t.mfx = p.mfxOn > 0 ? 1 : 0;
      if (typeof p.mfxType === "number" && (p.mfxType | 0) !== this.mfx.type) this.mfx.setType(p.mfxType);
      if (typeof p.mfxMix === "number") this.mfx.mix = clamp(p.mfxMix, 0, 1);
      if (typeof p.mfxDepth === "number") this.mfx.depth = clamp(p.mfxDepth, 0, 1);
      if (typeof p.mfxRate === "number") this.mfx.rate = clamp(p.mfxRate, 0, 1);
      if (typeof p.mfxEcho === "number") this.mfx.echo = clamp(p.mfxEcho, 0, 1);
      if (typeof p.pogOn === "number") this.t.pog = p.pogOn > 0 ? 1 : 0;
      if (typeof p.pogDry === "number") this.pog.dry = clamp(p.pogDry, 0, 1);
      if (typeof p.pogSub === "number") this.pog.subLevel = clamp(p.pogSub, 0, 1);
      if (typeof p.pogUp === "number") this.pog.upLevel = clamp(p.pogUp, 0, 1);
      if (typeof p.syOn === "number") this.t.sy = p.syOn > 0 ? 1 : 0;
      if (typeof p.syType === "number") this.sy.setType(p.syType);
      if (typeof p.syLevel === "number") this.sy.level = clamp(p.syLevel, 0, 1);
      if (typeof p.syDry === "number") this.sy.dry = clamp(p.syDry, 0, 1);
      if (typeof p.syAttack === "number") this.sy.setAttack(clamp(p.syAttack, 0, 1));
      if (typeof p.syTone === "number") this.sy.setTone(clamp(p.syTone, 0, 1));
      if (typeof p.forkOn === "number") this.t.fork = p.forkOn > 0 ? 1 : 0;
      if (typeof p.forkDry === "number") this.fork.dry = clamp(p.forkDry, 0, 1);
      if (typeof p.forkV1 === "number") this.fork.l1 = clamp(p.forkV1, 0, 1);
      if (typeof p.forkV2 === "number") this.fork.l2 = clamp(p.forkV2, 0, 1);
      if (typeof p.forkI1 === "number") this.fork.i1 = clamp(Math.round(p.forkI1), -36, 36);
      if (typeof p.forkI2 === "number") this.fork.i2 = clamp(Math.round(p.forkI2), -36, 36);
      if (typeof p.forkDetune === "number") this.fork.detune = clamp(p.forkDetune, 0, 99);
      this.fork.update();
      if (typeof p.bdOn === "number") this.t.bd = p.bdOn > 0 ? 1 : 0;
      if (typeof p.bdLevel === "number") this.bd.level = clamp(p.bdLevel, 0, 1);
      if (typeof p.bdGain === "number") this.bd.gain = clamp(p.bdGain, 0, 1);
      if (typeof p.bdTone === "number") this.bd.setTone(clamp(p.bdTone, 0, 1));
      if (typeof p.cbOn === "number") this.t.cb = p.cbOn > 0 ? 1 : 0;
      if (typeof p.cbVolume === "number") this.cb.volume = clamp(p.cbVolume, 0, 1);
      if (typeof p.cbGain === "number") this.cb.gain = clamp(p.cbGain, 0, 1);
      if (typeof p.cbTone === "number") this.cb.setTone(clamp(p.cbTone, 0, 1));
      if (typeof p.cbMode === "number") this.cb.setMode(p.cbMode);
      if (typeof p.ddOn === "number") this.t.dd = p.ddOn > 0 ? 1 : 0;
      if (typeof p.ddMode === "number") this.dd.mode = clamp(p.ddMode | 0, 0, 9);
      if (typeof p.ddLevel === "number") this.dd.level = clamp(p.ddLevel, 0, 1);
      if (typeof p.ddFeedback === "number") this.dd.fb = clamp(p.ddFeedback, 0, 0.98);
      if (typeof p.ddTime === "number") this.dd.time = clamp(p.ddTime, 20, 2000);
      if (p.cmd === "ddHold") this.dd.hold = !!p.on;
      if (typeof p.nocOn === "number") this.t.noc = p.nocOn > 0 ? 1 : 0;
      if (typeof p.nocMode === "number") this.noc.mode = clamp(p.nocMode | 0, 0, 2);
      if (typeof p.nocLevel === "number") this.noc.level = clamp(p.nocLevel, 0, 1);
      if (typeof p.nocDecay === "number") this.noc.decay = clamp(p.nocDecay, 0, 1);
      if (typeof p.nocTone === "number") this.noc.tone = clamp(p.nocTone, 0, 1);
      if (typeof p.nocMod === "number") this.noc.mod = clamp(p.nocMod, 0, 1);
      this.noc.update();
      if (typeof p.loopOn === "number") this.t.loop = p.loopOn > 0 ? 1 : 0;
      if (typeof p.loopLevel === "number") this.loop.level = clamp(p.loopLevel, 0, 1);
      if (typeof p.loopDecay === "number") this.loop.decay = clamp(p.loopDecay, 0, 1);
      if (typeof p.loopMove === "number") this.loop.move = clamp(p.loopMove, 0, 1);
      if (typeof p.loopAutoRec === "number") this.loop.autoRec = p.loopAutoRec > 0;
      if (typeof p.loopRhythm === "number") this.loop.drums.pattern = clamp(p.loopRhythm | 0, 0, DRUM_PATTERNS.length - 1);
      if (typeof p.loopTempo === "number") this.loop.drums.bpm = clamp(p.loopTempo, 40, 240);
      if (typeof p.loopRhythmLevel === "number") this.loop.drums.level = clamp(p.loopRhythmLevel, 0, 1);
      if (typeof p.cmd === "string" && p.cmd.startsWith("loop")) this.loop.command(p.cmd, p.slot | 0, p.data);
    };
  }

  touchNote(hz) {
    let oldest = 0;
    for (let k = 0; k < 16; k++) {
      if (this.noteHist[k] > 0 && Math.abs(this.noteHist[k] / hz - 1) < NOTE_TOL) { this.noteTime[k] = currentFrame; return; }
      if (this.noteTime[k] < this.noteTime[oldest]) oldest = k;
    }
    this.noteHist[oldest] = hz; this.noteTime[oldest] = currentFrame;
  }

  startNote(hz) {
    this.noteHz = hz;
    this.mfx.noteOn();
    if (this.cresMs > 0) this.cresNoteTrig = true;
  }

  onPitchFrame() {
    const y = this.yin;
    const voiced = y.hz > 0 && y.rms >= this.trackGate && y.hz >= FLUTE_LO * 0.97 && y.hz <= FLUTE_HI * 1.03;
    if (!voiced) {
      this.candCount = 0;
      if (this.noteHz > 0 && ++this.unvoiced >= 4) { this.noteHz = 0; this.unvoiced = 0; }
      return;
    }
    this.unvoiced = 0;
    if (this.candCount > 0 && Math.abs(y.hz / this.cand - 1) < NOTE_TOL) this.candCount++;
    else { this.cand = y.hz; this.candCount = 1; }
    // Legato changes need 2 stable frames; a note from silence needs 3 (~30 ms) to skip breath noise.
    if (this.noteHz > 0) {
      if (this.candCount >= 2 && Math.abs(this.cand / this.noteHz - 1) >= NOTE_TOL) this.startNote(this.cand);
    } else if (this.candCount >= 3) {
      this.startNote(this.cand);
    }
    if (this.noteHz > 0) this.touchNote(this.noteHz);
  }

  postStatus() {
    const now = currentFrame;
    const win = sampleRate * (1 + Math.max(this.m.space > 0.01 ? this.hall.t60 : 0, this.m.mfx > 0.01 ? 4 : 0,
      this.m.noc > 0.01 ? this.noc.hall.t60 : 0) + (this.m.wet > 0.01 || this.m.dd > 0.01 ? 2 : 0));
    const notes = [], gen = [];
    for (let k = 0; k < 16; k++) if (this.noteHist[k] > 0 && now - this.noteTime[k] < win) notes.push(this.noteHist[k]);
    const frzActive = this.frz.active;
    if (!frzActive && !this.frz.layers.some(l => l.on)) this.frzNotes.length = 0;
    for (const hz of this.frzNotes) gen.push(hz);
    if (this.m.mfx > 0.01 && this.mfx.p.pitch === "fifth" && this.noteHz > 0) gen.push(this.noteHz * 1.5);
    if (this.noteHz > 0) {
      if ((this.m.pog > 0.01 && this.pog.subLevel > 0.01) || (this.m.sy > 0.01 && this.sy.cfg.down > 0)) gen.push(this.noteHz * 0.5);
      if ((this.m.pog > 0.01 && this.pog.upLevel > 0.01) || (this.m.sy > 0.01 && this.sy.cfg.up > 0)
        || (this.m.dd > 0.01 && this.dd.mode === 6)) gen.push(this.noteHz * 2);
      if (this.m.fork > 0.01) {
        if (this.fork.l1 > 0.01) gen.push(this.noteHz * Math.pow(2, this.fork.i1 / 12));
        if (this.fork.l2 > 0.01) gen.push(this.noteHz * Math.pow(2, this.fork.i2 / 12));
      }
    }
    const sr = sampleRate;
    const loops = this.loop.slots.map(s => ({
      st: s.rec ? "rec" : s.arm ? "arm" : s.play ? (s.od ? "od" : "play") : s.len ? "stop" : "empty",
      p: s.len && !s.rec ? s.pos / s.len : 0, sec: (s.rec ? s.pos : s.len) / sr,
      undo: s.canUndo ? 1 : s.canRedo ? 2 : 0,
    }));
    const d = this.loop.drums;
    const beat = d.running && d.on ? Math.floor(d.pos * 4 / d.barLen) % 4 : -1;
    this.port.postMessage({ type: "status", hz: this.noteHz, frz: frzActive, notes, gen, loops, beat });
  }

  process(inputs, outputs) {
    const output = outputs[0];
    const outL = output && output[0];
    if (!outL) return true;
    const outR = output[1] || null;
    const input = inputs[0];
    const inCh = input && input.length ? input[0] : null;
    const n = outL.length;

    if (this.pendingGrainFreeze) {
      this.pendingGrainFreeze = false;
      this.frz.capture();
      if (this.noteHz > 0 && this.frzNotes.length < 8) this.frzNotes.push(this.noteHz);
    }

    const t = this.t, m = this.m;
    for (const k in t) m[k] += 0.25 * (t[k] - m[k]);
    // Crescendo outputs the shaped flute itself, so it sounds even with monitoring off.
    const dryLevel = Math.max(m.dry, m.cres);
    const harmOn = m.h1 > 1e-4 || m.h2 > 1e-4;
    const mfxOn = m.mfx > 1e-4, pogOn = m.pog > 1e-4, syOn = m.sy > 1e-4;
    const forkOn = m.fork > 1e-4, bdOn = m.bd > 1e-4, cbOn = m.cb > 1e-4, nocOn = m.noc > 1e-4, loopOn = m.loop > 1e-4, ddOn = m.dd > 1e-4;
    // Looper passes the flute through like a real looper pedal, so it counts as an insert for the dry path.
    const ins = Math.max(m.mfx, m.pog, m.sy, m.fork, m.bd, m.cb, m.noc, m.loop, m.dd);
    this.mfx.floor = this.sy.floor = this.bd.gate.floor = this.cb.gate.floor = this.trackGate;
    const cresOn = this.cresMs > 0;
    const cresInc = cresOn ? 1 / (this.cresMs * 0.001 * sampleRate) : 0;
    const cresDuckDec = 1 / (0.008 * sampleRate), cresSilDec = 1 / (0.1 * sampleRate);
    const gateLin = this.trackGate * 0.7;

    const delayTarget = Math.max(1, (this.delayMs / 1000) * sampleRate);
    const bufLen = this.buf.length;
    const wet = m.wet, fb = m.fb;

    let gateOpen = false;
    if (inCh) {
      let avg = 0;
      for (let i = 0; i < inCh.length; i++) avg += Math.abs(inCh[i]);
      avg /= Math.max(1, inCh.length);
      gateOpen = avg >= this.gate;
    }

    const th2 = this.trackGate * this.trackGate * 0.5;
    const offHold = 0.06 * sampleRate;

    for (let i = 0; i < n; i++) {
      const x = (gateOpen ? inCh[i] : 0) * this.inGain;

      this.lvl += this.lvlA * (x * x - this.lvl);
      if (this.inOn) {
        if (this.lvl < th2 * 0.25) { if (++this.offSamples > offHold) this.inOn = false; }
        else this.offSamples = 0;
      } else if (this.lvl > th2) {
        this.inOn = true; this.offSamples = 0;
      }

      if (this.yin.push(x)) this.onPitchFrame();

      // Crescendo: duck quickly on each new note (onset transient or pitch change), then swell up.
      const ax = Math.abs(x);
      this.cFast += (ax > this.cFast ? this.cFastA : this.cFastR) * (ax - this.cFast);
      this.cSlow += this.cSlowA * (ax - this.cSlow);
      let cg = 1;
      if (cresOn) {
        if (this.cresRefr > 0) this.cresRefr--;
        const transient = this.cresRefr === 0 && this.cFast > gateLin && this.cFast > this.cSlow * this.cresRatio;
        if (transient || this.cresNoteTrig) { this.cresDuck = true; this.cresRefr = 0.15 * sampleRate; this.cresNoteTrig = false; }
        if (this.cresDuck) { this.cres -= cresDuckDec; if (this.cres <= 0) { this.cres = 0; this.cresDuck = false; } }
        else if (this.inOn) this.cres = Math.min(1, this.cres + cresInc);
        else this.cres = Math.max(0, this.cres - cresSilDec);
        const c = this.cres;
        cg = c * c * (3 - 2 * c);
      } else this.cres = 1;
      this.frz.write(x);
      const flute = x * cg;
      // Insert pedals in board order POG → Pitch Fork → SY → BD-2 → Cheese Ball → Multi; their output is heard
      // on its own and feeds Echo and its reverb. Nocturne goes last, after the echo.
      let cL = flute, cR = flute;
      if (pogOn) cL = cR = flute + (this.pog.process(flute) - flute) * m.pog;
      if (forkOn) cL = cR = cL + (this.fork.process(cL) - cL) * m.fork;
      if (syOn) {
        this.sy.process((cL + cR) * 0.5);
        cL += (this.sy.outL - cL) * m.sy; cR += (this.sy.outR - cR) * m.sy;
      }
      if (bdOn) {
        const y = this.bd.process((cL + cR) * 0.5);
        cL += (y - cL) * m.bd; cR += (y - cR) * m.bd;
      }
      if (cbOn) {
        const y = this.cb.process((cL + cR) * 0.5);
        cL += (y - cL) * m.cb; cR += (y - cR) * m.cb;
      }
      if (mfxOn) {
        this.mfx.process((cL + cR) * 0.5);
        cL += (this.mfx.outL - cL) * m.mfx; cR += (this.mfx.outR - cR) * m.mfx;
      }
      if (ddOn) {
        this.dd.process((cL + cR) * 0.5);
        cL += this.dd.outL * m.dd; cR += this.dd.outR * m.dd;
      }
      const src = (cL + cR) * 0.5;

      // Gliding delay time (tape-like) instead of jumping, so moving the Time knob doesn't click.
      this.curDelay += this.delayA * (delayTarget - this.curDelay);
      const rp = this.w - this.curDelay;
      let i0 = Math.floor(rp);
      const fr = rp - i0;
      i0 = ((i0 % bufLen) + bufLen) % bufLen;
      const i1 = i0 + 1 === bufLen ? 0 : i0 + 1;
      const d = this.buf[i0] + (this.buf[i1] - this.buf[i0]) * fr;
      const echo = d * wet;
      this.buf[this.w] = softClip(src + d * fb);
      this.w = this.w + 1 === bufLen ? 0 : this.w + 1;

      const hv1 = harmOn ? this.h1.process(flute) * m.h1 : 0;
      const hv2 = harmOn ? this.h2.process(flute) * m.h2 : 0;
      const frzOut = m.frz > 1e-4 ? this.frz.process() * m.frz : 0;
      const fx = echo + frzOut;
      const direct = flute * dryLevel * (1 - ins);

      // Send-style: lowering Space lets the tail ring out instead of cutting it.
      this.hall.process((src + echo + hv1 + hv2 + frzOut) * m.space);
      // Direct flute only when monitoring is on; with every pedal off and no monitor the output is silent.
      let L = direct + cL * ins + fx + hv1 + hv2 * 0.6 + this.hall.outL;
      let R = direct + cR * ins + fx + hv1 * 0.6 + hv2 + this.hall.outR;
      if (nocOn) {
        this.noc.process((L + R) * 0.5);
        L += this.noc.outL * m.noc; R += this.noc.outR * m.noc;
      }
      if (loopOn) {
        this.loop.process((L + R) * 0.5, this.inOn);
        L += this.loop.outL * m.loop; R += this.loop.outR * m.loop;
      }

      outL[i] = softClip(L * this.outVol);
      if (outR) outR[i] = softClip(R * this.outVol);
    }

    while (this.loop.saveQueue.length) {
      const k = this.loop.saveQueue.shift(), s = this.loop.slots[k];
      if (s.len === 0) continue;
      const data = s.buf.slice(0, s.len);
      this.port.postMessage({ type: "loopData", slot: k, sr: sampleRate, data }, [data.buffer]);
    }
    if (++this.blocks >= STATUS_EVERY_BLOCKS) { this.blocks = 0; this.postStatus(); }
    return true;
  }
}

registerProcessor("mic-delay-processor", MicDelayProcessor);
