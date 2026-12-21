const TAU = Math.PI * 2;
const FLUTE_LO = 262, FLUTE_HI = 2093;
const YIN_THRESHOLD = 0.15;
const NOTE_TOL = 0.03;
const STATUS_EVERY_BLOCKS = 12;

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
    this.bufs = this.len.map(l => new Float32Array(nextPow2(Math.ceil(l + 2 * this.md) + 4)));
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
// Cycle mode builds a 4-voice chord from ONE capture (each voice = same sample at its own playback
// rate) and walks a slow progression over a pedal; it never needs pitch detection to sound right.
const FRZ_LAYERS = 4, FRZ_GRAINS = 4;
// Voicings in semitones from the captured note: [pedal, v2, v3, v4] per step.
const FRZ_CYCLES = [
  null,
  [[-12, -5, 0, 4], [-12, -7, -3, 0], [-12, -5, 2, 7]],     // Ionian: I – IV/I – Isus2
  [[-12, -5, 0, 3], [-12, -4, 0, 3], [-12, -2, 2, 5]],      // Aeolian: i – bVI/i – bVII/i
  [[-12, -5, 0, 3], [-12, -7, -3, 0], [-12, -5, 2, 7]],     // Dorian: i – IV/i – isus2
  [[-12, -5, 0, 4], [-12, -3, 2, 6], [-12, -5, -1, 4]],     // Lydian: I – II/I – Imaj7
  [[-12, -5, 0, 4], [-12, -2, 2, 5], [-12, -5, 0, 7]],      // Mixolydian: I – bVII/I – I5
  [[-12, -5, 0, 7], [-14, -7, -2, 5], [-16, -9, -4, 3]],    // Planing fifths: I5 – bVII5 – bVI5
];
const CYC_VOICE_GAIN = [0.5, 0.36, 0.36, 0.32];
const BREATH_SEC = 11;
class GrainFreeze {
  constructor() {
    const sr = sampleRate;
    this.ringLen = Math.round(0.6 * sr); this.ring = new Float32Array(this.ringLen); this.rw = 0;
    this.capLen = Math.round(0.4 * sr);
    const grains = () => Array.from({ length: FRZ_GRAINS }, () => ({ start: 0, len: 1, i: 0, rate: 1 }));
    this.layers = Array.from({ length: FRZ_LAYERS }, () => ({
      buf: new Float32Array(this.capLen + 2), on: false, gain: 0, target: 0, rate: 1, grains: grains(),
    }));
    this.move = 0.3; this.fadeInc = 1 / (0.8 * sr);
    this.cycle = 0; this.stepSec = 18; this.xfSec = 5;
    this.cycBuf = new Float32Array(this.capLen + 2);
    this.cycOn = false; this.cycGain = 0; this.cycTarget = 0; this.step = 0; this.stepT = 0; this.breath = 0;
    // Each voice has two grain sets so a changing voice can crossfade (equal power) from old to new pitch;
    // voices that keep their note (the pedal, common tones) are not touched.
    this.voices = Array.from({ length: 4 }, () => ({
      sets: [{ rate: 1, semis: 0, grains: grains() }, { rate: 1, semis: 0, grains: grains() }], cur: 0, x: 1,
    }));
  }
  write(x) { this.ring[this.rw] = x; this.rw = this.rw + 1 === this.ringLen ? 0 : this.rw + 1; }
  spawn(g, rate) {
    g.len = Math.round((0.1 + 0.12 * Math.random()) * sampleRate);
    g.rate = rate * Math.pow(2, (Math.random() * 2 - 1) * this.move * 12 / 1200);
    g.start = Math.floor(Math.random() * Math.max(1, this.capLen - g.len * g.rate - 2));
    g.i = 0;
  }
  grab(dst) {
    let k = (this.rw - this.capLen + this.ringLen) % this.ringLen;
    for (let i = 0; i < this.capLen; i++) { dst[i] = this.ring[k]; k = k + 1 === this.ringLen ? 0 : k + 1; }
  }
  capture() {
    let layer = this.layers.find(l => !l.on);
    if (!layer) layer = this.layers.reduce((a, b) => (b.gain < a.gain ? b : a));
    this.grab(layer.buf);
    layer.on = true; layer.gain = 0; layer.target = 1;
    layer.grains.forEach((g, n) => { this.spawn(g, 1); g.i = Math.floor(n * g.len / FRZ_GRAINS); });
  }
  get steps() { return FRZ_CYCLES[this.cycle] || FRZ_CYCLES[1]; }
  stepLen(k) { return this.stepSec * sampleRate * (k === 0 ? 1.5 : 1); } // the home chord lasts 1.5x
  setVoice(v, semis, crossfade) {
    if (v.sets[v.cur].semis === semis && crossfade) return;
    const idx = crossfade ? 1 - v.cur : v.cur, set = v.sets[idx];
    set.semis = semis; set.rate = Math.pow(2, semis / 12);
    set.grains.forEach((g, n) => { this.spawn(g, set.rate); g.i = Math.floor(n * g.len / FRZ_GRAINS); });
    v.cur = idx; v.x = crossfade ? 0 : 1;
  }
  startCycle() {
    this.grab(this.cycBuf);
    this.cycOn = true; this.cycGain = 0; this.cycTarget = 1; this.step = 0; this.stepT = 0;
    this.steps[0].forEach((s, k) => this.setVoice(this.voices[k], s, false));
  }
  advance() {
    this.step = (this.step + 1) % this.steps.length; this.stepT = 0;
    this.steps[this.step].forEach((s, k) => this.setVoice(this.voices[k], s, true));
  }
  // In cycle mode the Freeze button starts the cycle, then each press jumps to the next chord.
  press() {
    if (!this.cycle) this.capture();
    else if (this.cycOn && this.cycTarget > 0) this.advance();
    else this.startCycle();
  }
  release() { for (const l of this.layers) l.target = 0; this.cycTarget = 0; }
  get cycActive() { return this.cycOn && this.cycTarget > 0; }
  get active() { return this.layers.some(l => l.on && l.target > 0) || this.cycActive; }
  get anyOn() { return this.layers.some(l => l.on) || this.cycOn; }
  grainSum(grains, buf, rate) {
    let s = 0;
    for (const g of grains) {
      const w = 0.5 - 0.5 * Math.cos(TAU * g.i / g.len);
      const pos = g.start + g.i * g.rate, idx = pos | 0, fr = pos - idx;
      s += w * (buf[idx] + (buf[idx + 1] - buf[idx]) * fr);
      if (++g.i >= g.len) this.spawn(g, rate);
    }
    return s;
  }
  process() {
    let out = 0;
    for (const l of this.layers) {
      if (!l.on) continue;
      if (l.gain < l.target) l.gain = Math.min(l.target, l.gain + this.fadeInc);
      else if (l.gain > l.target) l.gain = Math.max(l.target, l.gain - this.fadeInc);
      if (l.gain === 0 && l.target === 0) { l.on = false; continue; }
      out += this.grainSum(l.grains, l.buf, 1) * 0.5 * l.gain;
    }
    if (this.cycOn) {
      if (this.cycGain < this.cycTarget) this.cycGain = Math.min(this.cycTarget, this.cycGain + this.fadeInc);
      else if (this.cycGain > this.cycTarget) this.cycGain = Math.max(this.cycTarget, this.cycGain - this.fadeInc);
      if (this.cycGain === 0 && this.cycTarget === 0) { this.cycOn = false; return out; }
      if (this.cycTarget > 0 && ++this.stepT >= this.stepLen(this.step)) this.advance();
      // Slow "breathing" (±1.5 dB, period not a multiple of the step) so a held chord never sounds static.
      this.breath += 1 / (BREATH_SEC * sampleRate); if (this.breath >= 1) this.breath -= 1;
      const xInc = 1 / (this.xfSec * sampleRate);
      let s = 0;
      for (let k = 0; k < 4; k++) {
        const v = this.voices[k], cur = v.sets[v.cur];
        let y;
        if (v.x < 1) {
          v.x = Math.min(1, v.x + xInc);
          const old = v.sets[1 - v.cur], a = v.x * Math.PI / 2;
          y = this.grainSum(cur.grains, this.cycBuf, cur.rate) * Math.sin(a) + this.grainSum(old.grains, this.cycBuf, old.rate) * Math.cos(a);
        } else y = this.grainSum(cur.grains, this.cycBuf, cur.rate);
        s += y * CYC_VOICE_GAIN[k];
      }
      out += s * this.cycGain * (1 + 0.17 * Math.sin(TAU * this.breath));
    }
    return out;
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

// Tanpura-style drone: additive voices (harmonics via the Chebyshev sine recurrence) with a slow
// "jivari" sweep of the upper harmonics and staggered re-plucks. Synthesized, so it never needs
// pitch tracking; ducks a few dB while the flute plays so intonation stays audible.
const DRONE_VOICINGS = [[0, 7, 12], [0, 7, 12, 24], [0, 7, 14], [0, 5, 12]]; // 1-5-8, 1-5-8-8, 1-5-9, 1-4-8
const DRONE_HARM = 10;
class Drone {
  constructor() {
    this.voices = [];
    this.tonicHz = 146.83; this.voicing = 1; this.move = 0.3; this.duckDb = 4.5;
    this.duck = 1; this.duckA = timeCoef(0.08); this.duckR = timeCoef(0.6);
    this.pluckT = 0; this.next = 0;
    this.build();
  }
  build() {
    this.voices = DRONE_VOICINGS[this.voicing].map((s, k) => {
      const hz = this.tonicHz * Math.pow(2, s / 12);
      // Two slightly detuned oscillators per string, each a unit phasor rotated every sample (no sin/cos).
      const osc = [-1.5, 1.5].map(c => {
        const w = TAU * hz * Math.pow(2, c / 1200) / sampleRate, a = TAU * Math.random();
        return { c: Math.cos(a), s: Math.sin(a), rc: Math.cos(w), rs: Math.sin(w) };
      });
      return {
        hz, osc, pl: 1, w: null, jv: Math.random(), jvInc: (0.05 + 0.04 * k) / sampleRate,
        gain: k === 0 ? 0.5 : s >= 24 ? 0.2 : 0.32,
      };
    });
    this.plDecay = Math.exp(-1 / (0.9 * sampleRate));
  }
  set(tonicHz, voicing) {
    if (Math.abs(tonicHz / this.tonicHz - 1) < 1e-6 && voicing === this.voicing) return;
    this.tonicHz = tonicHz; this.voicing = voicing; this.build();
  }
  // Sum of harmonics 1..N of a phasor (sin θ from s, 2cos θ from c) weighted by `w`.
  partials(o, w) {
    const c2 = 2 * o.c;
    let a = 0, b = o.s, sum = 0;
    for (let h = 0; h < DRONE_HARM; h++) { sum += b * w[h]; const nx = c2 * b - a; a = b; b = nx; }
    return sum;
  }
  process(playing) {
    const sr = sampleRate, mv = this.move;
    const tgt = playing ? Math.pow(10, -this.duckDb / 20) : 1;
    this.duck += (tgt < this.duck ? this.duckA : this.duckR) * (tgt - this.duck);
    // Re-pluck one string every ~1.3 s in turn (Pa-Sa-Sa-Sa feel); Movement sets how pronounced.
    if (++this.pluckT >= 1.3 * sr) { this.pluckT = 0; this.next = (this.next + 1) % this.voices.length; this.voices[this.next].pl = 1 + this.move * 0.5; }
    const refresh = (this.pluckT & 63) === 0;
    let L = 0, R = 0;
    for (let k = 0; k < this.voices.length; k++) {
      const v = this.voices[k];
      v.pl = 1 + (v.pl - 1) * this.plDecay;
      v.jv += v.jvInc; if (v.jv >= 1) v.jv -= 1;
      if (refresh || !v.w) {
        // Jivari: a bump of emphasis wandering over harmonics 3..8, on a 0.62-per-harmonic tilt.
        const peak = 3 + 5 * mv * (0.5 + 0.5 * Math.sin(TAU * v.jv));
        v.w ||= new Float32Array(DRONE_HARM);
        for (let h = 0; h < DRONE_HARM; h++) { const d = (h + 1 - peak) / 1.6; v.w[h] = Math.pow(0.62, h) * (1 + 1.5 * Math.exp(-d * d)); }
      }
      let y = 0;
      for (const o of v.osc) {
        const c = o.c * o.rc - o.s * o.rs, s = o.c * o.rs + o.s * o.rc;
        // Renormalize so rounding never makes the phasor grow or shrink.
        const nr = 1.5 - 0.5 * (c * c + s * s); o.c = c * nr; o.s = s * nr;
        y += this.partials(o, v.w) * 0.5;
      }
      y *= v.gain * v.pl * 0.3;
      L += y * (k & 1 ? 0.8 : 1); R += y * (k & 1 ? 1 : 0.8);
    }
    this.outL = L * this.duck; this.outR = R * this.duck;
  }
}

// Rhythmic tremolo/gate locked to a tempo. Patterns are 16 (or 12, triplets) steps per 4/4 bar;
// each hit opens a pulse lasting half the gap to the next hit. Softness morphs square → sine.
const PULSE_PATTERNS = [
  "x...x...x...x...", "x.x.x.x.x.x.x.x.", "xxxxxxxxxxxx", "xxxxxxxxxxxxxxxx", "x..x..x..x..x..x", "x.xxx.xxx.xxx.xx",
];
class Pulse {
  constructor() {
    this.bpm = 90; this.pattern = 1; this.depth = 0.8; this.soft = 0.3;
    this.pos = 0; this.g = 1; this.gA = timeCoef(0.002);
    this.setPattern(1);
  }
  setPattern(k) {
    this.pattern = clamp(k | 0, 0, PULSE_PATTERNS.length - 1);
    const p = PULSE_PATTERNS[this.pattern], n = p.length, hits = [];
    for (let i = 0; i < n; i++) if (p[i] === "x") hits.push(i);
    this.steps = n;
    this.gap = new Float32Array(n).fill(0); this.start = new Int16Array(n).fill(-1);
    // For each step, remember which hit it belongs to and how long that hit's pulse spans.
    for (let h = 0; h < hits.length; h++) {
      const a = hits[h], b = h + 1 < hits.length ? hits[h + 1] : hits[0] + n, span = b - a;
      for (let s = a; s < b; s++) { this.start[s % n] = a; this.gap[s % n] = span; }
    }
  }
  process() {
    const bar = 4 * 60 / this.bpm * sampleRate;
    this.pos += 1; if (this.pos >= bar) this.pos -= bar;
    const stepF = this.pos / bar * this.steps, s = Math.floor(stepF);
    let rel = stepF - this.start[s]; if (rel < 0) rel += this.steps;
    const p = rel / this.gap[s];
    const sq = p < 0.5 ? 1 : 0, sn = 0.5 + 0.5 * Math.cos(TAU * p);
    const target = 1 - this.depth * (1 - ((1 - this.soft) * sq + this.soft * sn));
    this.g += this.gA * (target - this.g);
    return this.g;
  }
}

// Single tape loop that wears out (Frippertronics / Basinski): every pass loses level and highs and
// picks up wow, so it never builds up feedback. One button: record → close & overdub → toggle overdub.
const TAPE_MAX_SEC = 30;
class TapeLoop {
  constructor() {
    this.buf = new Float32Array(Math.round(TAPE_MAX_SEC * sampleRate));
    this.len = 0; this.pos = 0; this.rec = false; this.od = false; this.play = false;
    this.wear = 0.3; this.wow = 0.3; this.speed = 1; this.level = 0.8;
    this.lp = 0; this.wowPh = 0; this.flPh = 0; this.gain = 0; this.gA = timeCoef(0.02); this.clearing = false;
  }
  press() {
    if (this.rec) {
      this.rec = false; this.len = Math.max(Math.round(0.2 * sampleRate), this.pos);
      const xf = Math.min(Math.round(0.01 * sampleRate), this.len >> 2);
      for (let i = 0; i < xf; i++) { const g = i / xf; this.buf[i] *= g; this.buf[this.len - 1 - i] *= g; }
      this.pos = 0; this.play = true; this.od = true; this.clearing = false;
    } else if (this.len === 0) { this.rec = true; this.pos = 0; this.gain = 1; this.clearing = false; }
    else if (!this.play) { this.play = true; this.od = false; this.clearing = false; }
    else this.od = !this.od;
  }
  clear() { if (this.rec) { this.rec = false; this.len = 0; } else this.clearing = true; this.od = false; }
  process(x) {
    if (this.rec) {
      this.buf[this.pos++] = x;
      if (this.pos >= this.buf.length) this.press();
      return 0;
    }
    if (this.len === 0) return 0;
    this.gain += this.gA * ((this.play && !this.clearing ? 1 : 0) - this.gain);
    if (this.clearing && this.gain < 1e-4) { this.len = 0; this.play = false; this.clearing = false; return 0; }
    if (!this.play) return 0;
    const sr = sampleRate, len = this.len;
    this.wowPh += 0.45 / sr; if (this.wowPh >= 1) this.wowPh -= 1;
    this.flPh += 7 / sr; if (this.flPh >= 1) this.flPh -= 1;
    const wob = this.wow * (0.004 * Math.sin(TAU * this.wowPh) + 0.0007 * Math.sin(TAU * this.flPh)) * sr;
    let rp = this.pos - wob; rp = ((rp % len) + len) % len;
    const i0 = Math.floor(rp), fr = rp - i0, i1 = i0 + 1 >= len ? 0 : i0 + 1;
    const y = this.buf[i0] + (this.buf[i1] - this.buf[i0]) * fr;
    // Wear: each pass multiplies by `pass` and a gentle low-pass, applied as the head writes back.
    const pass = 1 - 0.45 * this.wear, lpA = onePoleCoef(16000 - 13000 * this.wear);
    const wi = Math.floor(this.pos) % len;
    this.lp += lpA * (this.buf[wi] - this.lp);
    this.buf[wi] = Math.min(pass, 0.92) * this.lp + (this.od ? x : 0);
    this.pos += this.speed; if (this.pos >= len) this.pos -= len; else if (this.pos < 0) this.pos += len;
    return y * this.gain * this.level;
  }
}

class MicDelayProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.outVol = 0.8;
    this.inGain = 1.0;
    this.delayMs = 220;
    this.gate = 0.02;
    this.gateG = 0; this.gateHold = 0; this.gateA = timeCoef(0.002); this.gateR = timeCoef(0.05);

    this.maxDelaySec = 5;
    this.buf = new Float32Array(Math.floor(sampleRate * this.maxDelaySec));
    this.w = 0;
    this.curDelay = this.delayMs * 0.001 * sampleRate;
    this.delayA = timeCoef(0.08);

    // Mix targets (t) and per-block smoothed values (m) to avoid zipper noise.
    this.t = { dry: 0, wet: 0, fb: 0.35, space: 0, frz: 0, h1: 0, h2: 0, drone: 0, pulse: 0, tape: 0 };
    this.m = { dry: 0, wet: 0, fb: 0.35, space: 0, frz: 0, h1: 0, h2: 0, drone: 0, pulse: 0, tape: 0 };
    this.trackGate = dbToLin(-36);

    this.lvl = 0; this.lvlA = timeCoef(0.012);
    this.inOn = false; this.offSamples = 0;

    this.yin = new YinTracker();
    this.noteHz = 0; this.cand = 0; this.candCount = 0; this.unvoiced = 0;
    this.noteHist = new Float32Array(16); this.noteTime = new Float64Array(16);

    this.hall = new HallShimmer();
    this.frz = new GrainFreeze(); this.frzNotes = []; this.pendingGrainFreeze = false; this.cycTonic = 0;
    this.h1 = new PitchShifter(0.5, 40); this.h2 = new PitchShifter(1.5, 40);
    this.drone = new Drone(); this.pulse = new Pulse(); this.pulseDest = 0; this.tape = new TapeLoop();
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
      if (typeof p.frzLevel === "number") this.t.frz = clamp(p.frzLevel, 0, 1);
      if (typeof p.frzMove === "number") this.frz.move = clamp(p.frzMove, 0, 1);
      if (typeof p.frzFade === "number") this.frz.fadeInc = 1 / (clamp(p.frzFade, 0.02, 5) * sampleRate);
      if (typeof p.frzCycle === "number") {
        const c = clamp(p.frzCycle | 0, 0, FRZ_CYCLES.length - 1);
        if (c !== this.frz.cycle) { if (this.frz.cycOn) this.frz.cycTarget = 0; this.frz.cycle = c; }
      }
      if (typeof p.frzStep === "number") this.frz.stepSec = clamp(p.frzStep, 4, 120);
      if (typeof p.frzXfade === "number") this.frz.xfSec = clamp(p.frzXfade, 0.5, 15);
      if (p.cmd === "frz") this.pendingGrainFreeze = true;
      if (p.cmd === "frzClear") this.frz.release();
      if (typeof p.h1Mix === "number") this.t.h1 = clamp(p.h1Mix, 0, 1);
      if (typeof p.h2Mix === "number") this.t.h2 = clamp(p.h2Mix, 0, 1);
      if (typeof p.h1Int === "number") this.h1.setRatio(Math.pow(2, clamp(p.h1Int, -24, 24) / 12));
      if (typeof p.h2Int === "number") this.h2.setRatio(Math.pow(2, clamp(p.h2Int, -24, 24) / 12));
      if (typeof p.droneLevel === "number") this.t.drone = clamp(p.droneLevel, 0, 1);
      if (typeof p.droneHz === "number") this.drone.set(clamp(p.droneHz, 50, 1000), clamp((p.droneVoicing ?? this.drone.voicing) | 0, 0, DRONE_VOICINGS.length - 1));
      if (typeof p.droneMove === "number") this.drone.move = clamp(p.droneMove, 0, 1);
      if (typeof p.droneDuck === "number") this.drone.duckDb = clamp(p.droneDuck, 0, 12);
      if (typeof p.pulseDepth === "number") this.t.pulse = clamp(p.pulseDepth, 0, 1);
      if (typeof p.pulseBpm === "number") this.pulse.bpm = clamp(p.pulseBpm, 30, 240);
      if (typeof p.pulsePattern === "number" && (p.pulsePattern | 0) !== this.pulse.pattern) this.pulse.setPattern(p.pulsePattern);
      if (typeof p.pulseSoft === "number") this.pulse.soft = clamp(p.pulseSoft, 0, 1);
      if (typeof p.pulseDest === "number") this.pulseDest = clamp(p.pulseDest | 0, 0, 3);
      if (typeof p.tapeLevel === "number") this.t.tape = clamp(p.tapeLevel, 0, 1);
      if (typeof p.tapeWear === "number") this.tape.wear = clamp(p.tapeWear, 0, 1);
      if (typeof p.tapeWow === "number") this.tape.wow = clamp(p.tapeWow, 0, 1);
      if (typeof p.tapeSpeed === "number") this.tape.speed = [0.5, 1, -1][clamp(p.tapeSpeed | 0, 0, 2)];
      if (p.cmd === "tape") this.tape.press();
      if (p.cmd === "tapeClear") this.tape.clear();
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
    const win = sampleRate * (1 + (this.m.space > 0.01 ? this.hall.t60 : 0) + (this.m.wet > 0.01 ? 2 : 0));
    const notes = [], gen = [];
    for (let k = 0; k < 16; k++) if (this.noteHist[k] > 0 && now - this.noteTime[k] < win) notes.push(this.noteHist[k]);
    const frzActive = this.frz.active, f = this.frz;
    if (!f.anyOn) { this.frzNotes.length = 0; this.cycTonic = 0; }
    for (const hz of this.frzNotes) gen.push(hz);
    // The drone's own notes must never be mistaken for feedback.
    if (this.m.drone > 0.01) for (const v of this.drone.voices) gen.push(v.hz);
    let cyc = null;
    if (f.cycActive) {
      if (this.cycTonic > 0) for (const v of f.voices) gen.push(this.cycTonic * v.sets[v.cur].rate);
      cyc = { step: f.step, n: f.steps.length, left: (f.stepLen(f.step) - f.stepT) / sampleRate, tonic: this.cycTonic };
    }
    const tp = this.tape;
    const tape = { st: tp.rec ? "rec" : tp.len === 0 || tp.clearing ? "empty" : !tp.play ? "stop" : tp.od ? "od" : "play",
      p: tp.len && !tp.rec ? tp.pos / tp.len : 0, sec: (tp.rec ? tp.pos : tp.len) / sampleRate };
    this.port.postMessage({ type: "status", hz: this.noteHz, frz: frzActive, notes, gen, cyc, tape });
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
      const starting = this.frz.cycle && !this.frz.cycActive;
      this.frz.press();
      if (starting) this.cycTonic = this.noteHz;
      else if (!this.frz.cycle && this.noteHz > 0 && this.frzNotes.length < 8) this.frzNotes.push(this.noteHz);
    }

    const t = this.t, m = this.m;
    for (const k in t) m[k] += 0.25 * (t[k] - m[k]);
    const dryLevel = m.dry;
    const harmOn = m.h1 > 1e-4 || m.h2 > 1e-4;

    const delayTarget = Math.max(1, (this.delayMs / 1000) * sampleRate);
    const bufLen = this.buf.length;
    const wet = m.wet, fb = m.fb;

    // Input gate: opens fast, holds 150 ms after the last loud block, then fades out (no clicks).
    let gateTarget = 0;
    if (inCh) {
      let avg = 0;
      for (let i = 0; i < inCh.length; i++) avg += Math.abs(inCh[i]);
      avg /= Math.max(1, inCh.length);
      if (avg >= this.gate) this.gateHold = 0.15 * sampleRate;
      else this.gateHold = Math.max(0, this.gateHold - inCh.length);
      gateTarget = this.gateHold > 0 || this.gate <= 0 ? 1 : 0;
    }

    const th2 = this.trackGate * this.trackGate * 0.5;
    const offHold = 0.06 * sampleRate;

    for (let i = 0; i < n; i++) {
      this.gateG += (gateTarget > this.gateG ? this.gateA : this.gateR) * (gateTarget - this.gateG);
      const x = (inCh ? inCh[i] * this.gateG : 0) * this.inGain;

      this.lvl += this.lvlA * (x * x - this.lvl);
      if (this.inOn) {
        if (this.lvl < th2 * 0.25) { if (++this.offSamples > offHold) this.inOn = false; }
        else this.offSamples = 0;
      } else if (this.lvl > th2) {
        this.inOn = true; this.offSamples = 0;
      }

      if (this.yin.push(x)) this.onPitchFrame();

      this.frz.write(x);
      const flute = x;

      // Gliding delay time (tape-like) instead of jumping, so moving the Time knob doesn't click.
      this.curDelay += this.delayA * (delayTarget - this.curDelay);
      const rp = this.w - this.curDelay;
      let i0 = Math.floor(rp);
      const fr = rp - i0;
      i0 = ((i0 % bufLen) + bufLen) % bufLen;
      const i1 = i0 + 1 === bufLen ? 0 : i0 + 1;
      const d = this.buf[i0] + (this.buf[i1] - this.buf[i0]) * fr;
      const echo = d * wet;
      this.buf[this.w] = softClip(flute + d * fb);
      this.w = this.w + 1 === bufLen ? 0 : this.w + 1;

      const hv1 = harmOn ? this.h1.process(flute) * m.h1 : 0;
      const hv2 = harmOn ? this.h2.process(flute) * m.h2 : 0;
      const pg = m.pulse > 1e-4 ? 1 - m.pulse * (1 - this.pulse.process()) : 1, pd = this.pulseDest;
      const frzOut = m.frz > 1e-4 ? this.frz.process() * m.frz * (pd === 1 ? pg : 1) : 0;
      const fx = echo + frzOut;

      // Send-style: lowering Space lets the tail ring out instead of cutting it.
      this.hall.process((flute + echo + hv1 + hv2 + frzOut) * m.space);
      // Direct flute only when monitoring is on; with every pedal off and no monitor the output is silent.
      let L = flute * dryLevel + fx + hv1 + hv2 * 0.6 + this.hall.outL;
      let R = flute * dryLevel + fx + hv1 * 0.6 + hv2 + this.hall.outR;
      // The tape records what you hear (flute + effects), never the drone or itself.
      if (m.tape > 1e-4 || this.tape.rec) {
        const ty = this.tape.process(flute * (1 - dryLevel) + (L + R) * 0.5) * m.tape * (pd === 3 ? pg : 1);
        L += ty; R += ty;
      }
      if (m.drone > 1e-4) {
        this.drone.process(this.inOn);
        const dg = m.drone * (pd === 2 ? pg : 1);
        L += this.drone.outL * dg; R += this.drone.outR * dg;
      }
      if (pd === 0) { L *= pg; R *= pg; }

      outL[i] = softClip(L * this.outVol);
      if (outR) outR[i] = softClip(R * this.outVol);
    }

    if (++this.blocks >= STATUS_EVERY_BLOCKS) { this.blocks = 0; this.postStatus(); }
    return true;
  }
}

registerProcessor("mic-delay-processor", MicDelayProcessor);
