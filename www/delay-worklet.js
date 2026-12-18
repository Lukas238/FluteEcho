const TAU = Math.PI * 2;
const FLUTE_LO = 262, FLUTE_HI = 2093;
// Strings sit one octave below the flute so the synth never reproduces the detected pitch (no speaker->mic self-sustain).
const STRINGS_DIV = 2;
const SYNTH_LEVEL = 0.5;
const SUB_LEVEL = 1.4;
const YIN_THRESHOLD = 0.15;
const NOTE_TOL = 0.03;
const ONSET_WINDOW_SEC = 0.8;
const FREEZE_SEC = 1.5, FREEZE_XFADE_SEC = 0.15;
const FREEZE_IN_SEC = 0.4, FREEZE_OUT_SEC = 1.5;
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
function polyBlep(t, dt) {
  if (t < dt) { t /= dt; return t + t - t * t - 1; }
  if (t > 1 - dt) { t = (t - 1) / dt; return t * t + t + t + 1; }
  return 0;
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

// 4-line modulated FDN with a +12 st pitch shifter in the feedback path.
class ShimmerReverb {
  constructor() {
    const sr = sampleRate;
    this.diff = [4.77, 3.59, 12.73, 9.31].map(ms => new Allpass(Math.round(ms * sr / 1000), 0.7));
    this.len = [89.6, 112.3, 133.7, 157.9].map(ms => ms * sr / 1000);
    this.md = sr * 0.0004;
    this.bufs = this.len.map(l => new Float32Array(nextPow2(Math.ceil(l + 2 * this.md) + 4)));
    this.mask = this.bufs.map(b => b.length - 1);
    this.wi = new Int32Array(4);
    this.g = new Float32Array(4);
    this.setDecay(5);
    this.fb = 0;
    this.damp = new Float32Array(4); this.dampA = onePoleCoef(5500);
    this.lc = 1; this.ls = 0;
    const w = TAU * 0.45 / sr; this.rc = Math.cos(w); this.rs = Math.sin(w);
    this.shifter = new PitchShifter(2, 70);
    this.shLp1 = 0; this.shLp2 = 0; this.shHp = 0;
    this.shLpA = onePoleCoef(4500); this.shHpA = onePoleCoef(180);
    this.shState = 0;
    this.outL = 0; this.outR = 0;
  }
  setDecay(t60) {
    this.t60 = t60;
    for (let k = 0; k < 4; k++) this.g[k] = Math.pow(10, -3 * (this.len[k] / sampleRate) / t60);
  }
  read(k, delay) {
    const b = this.bufs[k], m = this.mask[k];
    const rp = this.wi[k] - delay;
    const i = Math.floor(rp), f = rp - i;
    const a = b[i & m];
    return a + (b[(i + 1) & m] - a) * f;
  }
  write(k, v) {
    this.bufs[k][this.wi[k]] = v;
    this.wi[k] = (this.wi[k] + 1) & this.mask[k];
  }
  process(x) {
    let s = this.fb * this.shState;
    s = s / (1 + Math.abs(s));
    let v = x + s;
    for (let k = 0; k < this.diff.length; k++) v = this.diff[k].process(v);

    const c = this.lc * this.rc - this.ls * this.rs;
    const sn = this.lc * this.rs + this.ls * this.rc;
    const norm = 1.5 - 0.5 * (c * c + sn * sn);
    this.lc = c * norm; this.ls = sn * norm;

    const md = this.md, damp = this.damp, da = this.dampA;
    let o0 = this.read(0, this.len[0] + md * (1 + c));
    let o1 = this.read(1, this.len[1] + md * (1 + sn));
    let o2 = this.read(2, this.len[2] + md * (1 - c));
    let o3 = this.read(3, this.len[3] + md * (1 - sn));
    o0 = damp[0] += da * (o0 - damp[0]);
    o1 = damp[1] += da * (o1 - damp[1]);
    o2 = damp[2] += da * (o2 - damp[2]);
    o3 = damp[3] += da * (o3 - damp[3]);

    const a = o0 + o1, b = o0 - o1, cc = o2 + o3, d = o2 - o3;
    const vin = v * 0.5, g = this.g;
    this.write(0, vin + (a + cc) * 0.5 * g[0]);
    this.write(1, -vin + (b + d) * 0.5 * g[1]);
    this.write(2, vin + (a - cc) * 0.5 * g[2]);
    this.write(3, -vin + (b - d) * 0.5 * g[3]);

    this.outL = (o0 + 0.6 * o2) * 0.5;
    this.outR = (o1 + 0.6 * o3) * 0.5;

    const sh = this.shifter.process((o0 + o1 + o2 + o3) * 0.25);
    this.shLp1 += this.shLpA * (sh - this.shLp1);
    this.shLp2 += this.shLpA * (this.shLp1 - this.shLp2);
    this.shHp += this.shHpA * (this.shLp2 - this.shHp);
    this.shState = this.shLp2 - this.shHp;
  }
}

// OC-2 style divider: flip-flop on rising zero crossings (with hysteresis) -> square at f/2 -> warm LPF.
class SubOctave {
  constructor() {
    this.pre = new Biquad().lowpass(1000, 0.7);
    this.post1 = new Biquad().lowpass(400, 0.7);
    this.post2 = new Biquad().lowpass(400, 0.7);
    this.env = 0; this.atk = timeCoef(0.01); this.rel = timeCoef(0.08);
    this.armed = true; this.flip = 1;
  }
  tune(f0) {
    this.pre.lowpass(clamp(f0 * 1.5, 300, 3000), 0.7);
    const fc = clamp(f0 * 0.75, 90, 1600);
    this.post1.lowpass(fc, 0.7); this.post2.lowpass(fc, 0.7);
  }
  process(x) {
    const f = this.pre.process(x);
    const a = Math.abs(f);
    this.env += (a > this.env ? this.atk : this.rel) * (a - this.env);
    const h = this.env * 0.3;
    if (this.armed) { if (f > h) { this.flip = -this.flip; this.armed = false; } }
    else if (f < -h) this.armed = true;
    return this.post2.process(this.post1.process(this.flip * this.env));
  }
}

class StringVoice {
  constructor(o) {
    this.ratios = o.detune.map(c => Math.pow(2, c / 1200));
    this.ph = new Float64Array(this.ratios.length).map(() => Math.random());
    this.norm = 1 / this.ratios.length;
    this.atk = timeCoef(o.attack / 3); this.rel = timeCoef(o.release / 3);
    this.glide = timeCoef(0.05);
    this.vibInc = TAU * o.vibHz / sampleRate; this.vibDepth = o.vibDepth; this.vib = 0;
    this.bright = o.bright; this.minCut = o.minCut; this.maxCut = o.maxCut;
    this.f1 = new Biquad().lowpass(o.minCut, 0.7);
    this.f2 = new Biquad().lowpass(o.minCut, 0.7);
    this.freq = 0; this.target = 0; this.amp = 0; this.gate = false;
  }
  noteOn(hz) {
    if (this.amp < 0.001) this.freq = hz;
    this.target = hz; this.gate = true;
    const fc = clamp(hz * this.bright, this.minCut, this.maxCut);
    this.f1.lowpass(fc, 0.7); this.f2.lowpass(fc, 0.7);
  }
  noteOff() { this.gate = false; }
  process() {
    if (!this.gate && this.amp < 1e-5) { this.amp = 0; return 0; }
    this.amp += this.gate ? this.atk * (1 - this.amp) : -this.rel * this.amp;
    this.freq += this.glide * (this.target - this.freq);
    this.vib += this.vibInc; if (this.vib > TAU) this.vib -= TAU;
    const f = this.freq * (1 + this.vibDepth * this.amp * Math.sin(this.vib));
    let s = 0;
    for (let k = 0; k < this.ratios.length; k++) {
      const dt = f * this.ratios[k] / sampleRate;
      let p = this.ph[k];
      s += 2 * p - 1 - polyBlep(p, dt);
      p += dt; if (p >= 1) p -= 1;
      this.ph[k] = p;
    }
    return this.f2.process(this.f1.process(s * this.norm)) * this.amp;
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

// Pitch-follower voice (BOSS SY-1 / EHX MEL9 style). Its level is driven by the player's
// dynamics, so it fades with the flute and can't sustain itself from speaker bleed.
const SYN_STRINGS = 0, SYN_CHOIR = 1, SYN_ORGAN = 2, SYN_BASS = 3;
const SYN_ENV = [[0.25, 0.45], [0.35, 0.55], [0.015, 0.1], [0.02, 0.18]];
class SynthVoice {
  constructor() {
    this.ph = new Float64Array(4).map(() => Math.random());
    this.freq = 0; this.target = 0; this.glide = timeCoef(0.03);
    this.amp = 0; this.vib = 0; this.vibInc = TAU * 5.2 / sampleRate;
    this.lp1 = new Biquad(); this.lp2 = new Biquad();
    this.f1 = new Biquad().bandpass(700, 6); this.f2 = new Biquad().bandpass(1220, 8); this.f3 = new Biquad().bandpass(2600, 10);
    this.setType(SYN_STRINGS);
  }
  setType(t) {
    this.type = clamp(t | 0, 0, 3);
    this.atk = timeCoef(SYN_ENV[this.type][0] / 3); this.rel = timeCoef(SYN_ENV[this.type][1] / 3);
    if (this.target) this.setFreq(this.target);
  }
  setFreq(hz) {
    if (this.freq === 0 || this.amp < 0.001) this.freq = hz;
    this.target = hz;
    const mult = this.type === SYN_BASS ? 3 : this.type === SYN_STRINGS ? 4 : 6;
    const fc = clamp(hz * mult, 400, 7000);
    this.lp1.lowpass(fc, 0.7); this.lp2.lowpass(fc, 0.7);
  }
  saw(k, dt) {
    let p = this.ph[k];
    const v = 2 * p - 1 - polyBlep(p, dt);
    p += dt; if (p >= 1) p -= 1;
    this.ph[k] = p;
    return v;
  }
  process(level) {
    this.amp += (level > this.amp ? this.atk : this.rel) * (level - this.amp);
    if (this.freq === 0 || this.amp < 1e-5) return 0;
    this.freq += this.glide * (this.target - this.freq);
    this.vib += this.vibInc; if (this.vib > TAU) this.vib -= TAU;
    const f = this.freq * (1 + 0.003 * Math.sin(this.vib)), sr = sampleRate;
    let y;
    switch (this.type) {
      case SYN_STRINGS: {
        const d1 = f * 0.9954 / sr, d2 = f / sr, d3 = f * 1.0046 / sr;
        y = this.lp2.process(this.lp1.process((this.saw(0, d1) + this.saw(1, d2) + this.saw(2, d3)) / 3));
        break;
      }
      case SYN_CHOIR: {
        const src = (this.saw(0, f * 0.997 / sr) + this.saw(1, f * 1.003 / sr)) * 0.5;
        y = (this.f1.process(src) + this.f2.process(src) * 0.6 + this.f3.process(src) * 0.3) * 2.2;
        break;
      }
      case SYN_ORGAN: {
        let s = 0;
        const w = [1, 0.5, 0.35, 0.2];
        for (let k = 0; k < 4; k++) {
          this.ph[k] += f * (k + 1) / sr; if (this.ph[k] >= 1) this.ph[k] -= 1;
          s += w[k] * Math.sin(TAU * this.ph[k]);
        }
        y = s * 0.45;
        break;
      }
      default:
        y = this.lp2.process(this.lp1.process(this.saw(0, f / sr)));
    }
    return y * this.amp;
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
    this.feedback = 0.35;
    this.wet = 0.45;
    this.gate = 0.02;

    this.maxDelaySec = 5;
    this.buf = new Float32Array(Math.floor(sampleRate * this.maxDelaySec));
    this.w = 0;
    this.curDelay = this.delayMs * 0.001 * sampleRate;
    this.delayA = timeCoef(0.08);

    // Mix targets (t) and per-block smoothed values (m) to avoid zipper noise.
    this.t = { dry: 0, swell: 0, wet: this.wet, fb: this.feedback, sub: 0, shimmer: 0, cello: 0, strings: 0, pad: 0.8,
      cres: 0, space: 0, frz: 0, h1: 0, h2: 0, syn: 0 };
    this.m = { dry: 0, swell: 0, wet: this.wet, fb: this.feedback, sub: 0, shimmer: 0, cello: 0, strings: 0, pad: 0.8,
      cres: 0, space: 0, frz: 0, h1: 0, h2: 0, syn: 0 };
    this.swellMs = 0;
    this.celloDiv = 4;
    this.trackGate = dbToLin(-36);

    this.lvl = 0; this.lvlA = timeCoef(0.012);
    this.inOn = false; this.offSamples = 0; this.lastOnset = -1e12;
    this.swell = 1;
    this.subGate = 0; this.subGateA = timeCoef(0.01);

    this.sub = new SubOctave();
    this.cello = new StringVoice({ detune: [-4, 4], attack: 0.35, release: 0.9, vibHz: 4.8, vibDepth: 0.0025, bright: 4, minCut: 160, maxCut: 1800 });
    this.strings = new StringVoice({ detune: [-9, 0, 9], attack: 0.55, release: 1.2, vibHz: 5.6, vibDepth: 0.003, bright: 5, minCut: 600, maxCut: 5000 });
    this.yin = new YinTracker();
    this.noteHz = 0; this.cand = 0; this.candCount = 0; this.unvoiced = 0;
    this.noteHist = new Float32Array(16); this.noteTime = new Float64Array(16);

    this.rev = new ShimmerReverb();
    this.hall = new HallShimmer();
    this.frz = new GrainFreeze();
    this.h1 = new PitchShifter(0.5, 40); this.h2 = new PitchShifter(1.5, 40);
    this.synth = new SynthVoice(); this.synOct = 0; this.synEnv = 0;
    this.synEnvA = timeCoef(0.01); this.synEnvR = timeCoef(0.12);
    // Crescendo: per-note auto swell (TC Crescendo style).
    this.cresMs = 0; this.cresRatio = 2; this.cres = 1; this.cresDuck = false; this.cresRefr = 0; this.cresNoteTrig = false;
    this.cFast = 0; this.cSlow = 0;
    this.cFastA = timeCoef(0.002); this.cFastR = timeCoef(0.03); this.cSlowA = timeCoef(0.12);

    this.loopLen = Math.round(FREEZE_SEC * sampleRate);
    this.frLen = this.loopLen + Math.round(FREEZE_XFADE_SEC * sampleRate);
    this.frL = new Float32Array(this.frLen); this.frR = new Float32Array(this.frLen);
    this.loopL = new Float32Array(this.loopLen); this.loopR = new Float32Array(this.loopLen);
    this.fw = 0; this.fp = 0;
    this.frozen = false; this.fg = 0; this.fgTarget = 0;
    this.fgIn = 1 / (FREEZE_IN_SEC * sampleRate); this.fgOut = 1 / (FREEZE_OUT_SEC * sampleRate);
    this.pendingFreeze = false;
    this.frozenNotes = [];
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
      if (typeof p.decay === "number") this.rev.setDecay(clamp(p.decay, 0.5, 20));
      if (typeof p.shimmerFb === "number") this.rev.fb = clamp(p.shimmerFb, 0, 0.8);
      if (typeof p.swellMs === "number") { this.swellMs = clamp(p.swellMs, 0, 2000); this.t.swell = this.swellMs > 0 ? 1 : 0; }
      if (typeof p.subMix === "number") this.t.sub = clamp(p.subMix, 0, 1);
      if (typeof p.shimmerMix === "number") this.t.shimmer = clamp(p.shimmerMix, 0, 1);
      if (typeof p.celloMix === "number") this.t.cello = clamp(p.celloMix, 0, 1);
      if (typeof p.stringsMix === "number") this.t.strings = clamp(p.stringsMix, 0, 1);
      if (typeof p.padLevel === "number") this.t.pad = clamp(p.padLevel, 0, 1);
      if (typeof p.trackGate === "number") this.trackGate = dbToLin(clamp(p.trackGate, -80, 0));
      if (p.celloDiv === 2 || p.celloDiv === 4) {
        this.celloDiv = p.celloDiv;
        if (this.noteHz > 0) this.cello.noteOn(this.noteHz / this.celloDiv);
      }
      if (p.cmd === "freeze") this.pendingFreeze = true;
      if (p.cmd === "clear") this.fgTarget = 0;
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
      if (typeof p.synMix === "number") this.t.syn = clamp(p.synMix, 0, 1);
      if (typeof p.synType === "number") this.synth.setType(p.synType);
      if (typeof p.synOct === "number") {
        this.synOct = clamp(Math.round(p.synOct), -2, 1);
        if (this.noteHz > 0) this.synth.setFreq(this.noteHz * Math.pow(2, this.synOct));
      }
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
    this.cello.noteOn(hz / this.celloDiv);
    this.strings.noteOn(hz / STRINGS_DIV);
    this.sub.tune(hz);
    this.synth.setFreq(hz * Math.pow(2, this.synOct));
    if (this.cresMs > 0) this.cresNoteTrig = true;
  }

  releaseNote() {
    this.noteHz = 0; this.unvoiced = 0;
    this.cello.noteOff(); this.strings.noteOff();
  }

  onPitchFrame() {
    const y = this.yin;
    const voiced = y.hz > 0 && y.rms >= this.trackGate && y.hz >= FLUTE_LO * 0.97 && y.hz <= FLUTE_HI * 1.03;
    if (!voiced) {
      this.candCount = 0;
      if (this.noteHz > 0 && ++this.unvoiced >= 4) this.releaseNote();
      return;
    }
    this.unvoiced = 0;
    if (this.candCount > 0 && Math.abs(y.hz / this.cand - 1) < NOTE_TOL) this.candCount++;
    else { this.cand = y.hz; this.candCount = 1; }
    if (this.candCount < 2) return;
    if (this.noteHz > 0) {
      if (Math.abs(this.cand / this.noteHz - 1) >= NOTE_TOL) this.startNote(this.cand);
    } else if (currentFrame - this.lastOnset < ONSET_WINDOW_SEC * sampleRate) {
      // New notes only after a real input onset: steady speaker bleed can't start the synth.
      this.startNote(this.cand);
    }
    if (this.noteHz > 0) this.touchNote(this.noteHz);
  }

  captureFreeze() {
    const R = this.frLen, Lp = this.loopLen, X = R - Lp, start = this.fw;
    const layer = this.frozen;
    for (let i = 0; i < Lp; i++) {
      let k = start + i; if (k >= R) k -= R;
      let l = this.frL[k], r = this.frR[k];
      if (i < X) {
        let k2 = k + Lp; if (k2 >= R) k2 -= R;
        const ph = 0.5 * Math.PI * i / X, a = Math.sin(ph), b = Math.cos(ph);
        l = l * a + this.frL[k2] * b;
        r = r * a + this.frR[k2] * b;
      }
      if (layer) { this.loopL[i] = this.loopL[i] * 0.7 + l * 0.7; this.loopR[i] = this.loopR[i] * 0.7 + r * 0.7; }
      else { this.loopL[i] = l; this.loopR[i] = r; }
    }
    if (!layer) { this.fp = 0; this.fg = 0; this.frozenNotes.length = 0; }
    this.frozen = true; this.fgTarget = 1;
    const since = currentFrame - R;
    for (let k = 0; k < 16; k++) {
      if (this.noteHist[k] > 0 && this.noteTime[k] >= since && this.frozenNotes.length < 16) this.frozenNotes.push(this.noteHist[k]);
    }
  }

  postStatus() {
    const now = currentFrame;
    const win = sampleRate * (1 + (this.m.shimmer > 0.01 ? this.rev.t60 : 0) + (this.m.wet > 0.01 ? 2 : 0));
    const notes = [], gen = [];
    for (let k = 0; k < 16; k++) if (this.noteHist[k] > 0 && now - this.noteTime[k] < win) notes.push(this.noteHist[k]);
    if (this.frozen) for (const hz of this.frozenNotes) gen.push(hz);
    if (this.cello.amp > 0.01) gen.push(this.cello.freq);
    if (this.strings.amp > 0.01) gen.push(this.strings.freq);
    if (this.m.sub > 0.01 && this.noteHz > 0) gen.push(this.noteHz / 2);
    if (this.synth.amp > 0.005) gen.push(this.synth.target);
    this.port.postMessage({ type: "status", hz: this.noteHz, frozen: this.frozen && this.fgTarget > 0, frz: this.frz.active, notes, gen });
  }

  process(inputs, outputs) {
    const output = outputs[0];
    const outL = output && output[0];
    if (!outL) return true;
    const outR = output[1] || null;
    const input = inputs[0];
    const inCh = input && input.length ? input[0] : null;
    const n = outL.length;

    if (this.pendingFreeze) { this.pendingFreeze = false; this.captureFreeze(); }
    if (this.pendingGrainFreeze) { this.pendingGrainFreeze = false; this.frz.capture(); }

    const t = this.t, m = this.m;
    m.dry += 0.25 * (t.dry - m.dry);
    m.swell += 0.25 * (t.swell - m.swell);
    m.cres += 0.25 * (t.cres - m.cres);
    // Swell/Crescendo output the shaped flute themselves, so they sound even with monitoring off.
    const dryLevel = Math.max(m.dry, m.swell, m.cres);
    m.space += 0.25 * (t.space - m.space);
    m.frz += 0.25 * (t.frz - m.frz);
    m.h1 += 0.25 * (t.h1 - m.h1);
    m.h2 += 0.25 * (t.h2 - m.h2);
    m.syn += 0.25 * (t.syn - m.syn);
    const harmOn = m.h1 > 1e-4 || m.h2 > 1e-4;
    const cresOn = this.cresMs > 0;
    const cresInc = cresOn ? 1 / (this.cresMs * 0.001 * sampleRate) : 0;
    const cresDuckDec = 1 / (0.008 * sampleRate), cresSilDec = 1 / (0.1 * sampleRate);
    const gateLin = this.trackGate * 0.7;
    m.wet += 0.25 * (t.wet - m.wet);
    m.fb += 0.25 * (t.fb - m.fb);
    m.sub += 0.25 * (t.sub - m.sub);
    m.shimmer += 0.25 * (t.shimmer - m.shimmer);
    m.cello += 0.25 * (t.cello - m.cello);
    m.strings += 0.25 * (t.strings - m.strings);
    m.pad += 0.25 * (t.pad - m.pad);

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

    const swellOn = this.swellMs > 0;
    const swInc = swellOn ? 1 / (this.swellMs * 0.001 * sampleRate) : 0;
    const swDec = 1 / (0.12 * sampleRate);
    const th2 = this.trackGate * this.trackGate * 0.5;
    const offHold = 0.06 * sampleRate;

    for (let i = 0; i < n; i++) {
      const x = (gateOpen ? inCh[i] : 0) * this.inGain;

      this.lvl += this.lvlA * (x * x - this.lvl);
      if (this.inOn) {
        if (this.lvl < th2 * 0.25) { if (++this.offSamples > offHold) this.inOn = false; }
        else this.offSamples = 0;
      } else if (this.lvl > th2) {
        this.inOn = true; this.offSamples = 0; this.lastOnset = currentFrame + i;
      }

      if (this.yin.push(x)) this.onPitchFrame();

      let sg = 1;
      if (swellOn) {
        this.swell = this.inOn ? Math.min(1, this.swell + swInc) : Math.max(0, this.swell - swDec);
        const s = this.swell;
        sg = s * s * (3 - 2 * s);
      } else this.swell = 1;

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
      sg *= cg;
      this.frz.write(x);

      this.subGate += this.subGateA * ((this.inOn ? 1 : 0) - this.subGate);
      const subSig = this.sub.process(x) * SUB_LEVEL * this.subGate * m.sub * sg;
      const fluteDry = x * sg;
      const flute = fluteDry + subSig;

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

      const syn = (this.cello.process() * m.cello + this.strings.process() * m.strings) * SYNTH_LEVEL;

      const hv1 = harmOn ? this.h1.process(flute) * m.h1 : 0;
      const hv2 = harmOn ? this.h2.process(flute) * m.h2 : 0;
      this.synEnv += (ax > this.synEnv ? this.synEnvA : this.synEnvR) * (ax - this.synEnv);
      const syn2 = m.syn > 1e-4 ? this.synth.process(this.noteHz > 0 ? this.synEnv * 1.5 * cg : 0) * m.syn : 0;
      const frzOut = m.frz > 1e-4 ? this.frz.process() * m.frz : 0;
      const newFx = syn2 + frzOut;

      // Send-style: lowering the Shimmer slider lets the tail ring out instead of cutting it.
      this.rev.process((flute + echo + syn * 0.7) * m.shimmer);
      this.hall.process((flute + echo + hv1 + hv2 + newFx) * m.space);
      const fx = echo + syn + subSig + newFx;
      // Direct flute only when monitoring is on; with every pedal off and no monitor the output is silent.
      let L = fluteDry * dryLevel + fx + hv1 + hv2 * 0.6 + this.rev.outL + this.hall.outL;
      let R = fluteDry * dryLevel + fx + hv1 * 0.6 + hv2 + this.rev.outR + this.hall.outR;

      this.frL[this.fw] = fluteDry + fx + this.rev.outL;
      this.frR[this.fw] = fluteDry + fx + this.rev.outR;
      this.fw = this.fw + 1 === this.frLen ? 0 : this.fw + 1;

      if (this.frozen) {
        if (this.fg < this.fgTarget) this.fg = Math.min(this.fgTarget, this.fg + this.fgIn);
        else if (this.fg > this.fgTarget) this.fg = Math.max(this.fgTarget, this.fg - this.fgOut);
        const g = this.fg * m.pad;
        L += this.loopL[this.fp] * g;
        R += this.loopR[this.fp] * g;
        this.fp = this.fp + 1 === this.loopLen ? 0 : this.fp + 1;
        if (this.fg === 0 && this.fgTarget === 0) { this.frozen = false; this.frozenNotes.length = 0; }
      }

      outL[i] = softClip(L * this.outVol);
      if (outR) outR[i] = softClip(R * this.outVol);
    }

    if (++this.blocks >= STATUS_EVERY_BLOCKS) { this.blocks = 0; this.postStatus(); }
    return true;
  }
}

registerProcessor("mic-delay-processor", MicDelayProcessor);
