// Real-time modal cymbal, a port of modal.py to an AudioWorklet.
// Every mode is an exactly stepped damped oscillator. A strike is a stick on a
// Hertz spring and a held finger is a pad of point dampers, both solved
// implicitly each sample. A band-energy cascade stands in for the nonlinearity.

const A = 0.2032;          // radius, m
const CTL = 32;            // cascade control interval, samples
const KAPPA = 5.9e4, PEXP = 1.0, BAND_LO = 100.0;
const STICK_MASS = 0.003, KH = 1e9;
const PAD_RING = 6,  // slow() unrolls the pad's 1 + PAD_RING = 7 points
      PAD_RADIUS = 0.03, PAD_DAMPING = 1000.0;
// The pad touches modes below PAD_FMAX. The cascade drains the rest into them.
const PAD_FMAX = 6000;
const NP = 1 + PAD_RING;

class Engine {
  constructor(buf, fs) {
    const h = new Int32Array(buf, 0, 3);
    const M = this.M = h[0], np_ = h[1], nr = this.nr = h[2];
    let o = 12;
    const f32 = (n) => { const a = new Float32Array(buf, o, n); o += 4 * n; return a; };
    const f = f32(M), sigma = f32(M), n = f32(M), kind = f32(M), prof = f32(M);
    const h16 = new Uint16Array(buf, o, np_ * nr);
    this.W = Float32Array.from(h16, half);
    this.n = Int32Array.from(n); this.kind = Int32Array.from(kind); this.prof = Int32Array.from(prof);
    this.nprof = np_;
    this.prow = new Float64Array(np_);
    const k = this.k = 1 / fs;
    const c = this.c = Array.from({ length: 6 }, () => new Float64Array(M));
    this.w2 = new Float64Array(M);
    this.band = new Int32Array(M);
    let nb = 0;
    for (let m = 0; m < M; m++) {
      const w0 = 2 * Math.PI * f[m], s = sigma[m];
      const wd = Math.sqrt(Math.max(w0 * w0 - s * s, 1e-12));
      const e = Math.exp(-s * k), cs = Math.cos(wd * k), sn = Math.sin(wd * k);
      c[0][m] = e * (cs + s / wd * sn); c[1][m] = e * sn / wd;
      c[2][m] = -e * w0 * w0 / wd * sn; c[3][m] = e * (cs - s / wd * sn);
      c[4][m] = (1 - c[0][m]) / (w0 * w0); c[5][m] = c[1][m];
      this.w2[m] = w0 * w0;
      this.band[m] = Math.max(Math.floor(3 * Math.log2(Math.max(f[m], 1) / BAND_LO)), 0);
      nb = Math.max(nb, this.band[m] + 1);
    }
    this.nband = nb;
    this.padFmax = PAD_FMAX; this.f = f;
    this.count = new Float64Array(nb);
    for (let m = 0; m < M; m++) this.count[this.band[m]]++;
    this.q = new Float64Array(M); this.qd = new Float64Array(M);
    this.decay = new Float64Array(M).fill(1); this.gain = new Float64Array(M);
    this.cq = new Float64Array(M); this.cqd = new Float64Array(M);
    this.out = [this.shape(A * Math.hypot(0.7, 0.3), Math.atan2(0.3, 0.7)),
                this.shape(A * Math.hypot(0.5, 0.6), Math.atan2(-0.6, -0.5))];
    this.phis = new Float64Array(M);
    this.stick = { active: false, y: 0, v: 0, t: 0 };
    this.pad = Array.from({ length: NP }, () => new Float64Array(M));
    this.padInv = new Float64Array(NP * NP);
    this.padT = new Float64Array(M * NP);  // pad shapes interleaved by mode
    this.cp = new Float64Array(NP); this.vp = new Float64Array(NP);
    this.padOn = false; this.cf = 0; this.MP = 0;
    this.wv = new Float64Array(NP); this.F = new Float64Array(NP);
    this.since = 0;
    this.kappa = KAPPA;
  }

  // Mode shapes at one point.
  shape(r, th, dst = new Float64Array(this.M)) {
    const nr = this.nr, x = Math.min(r, A) / A * (nr - 1);
    const i = Math.min(Math.floor(x), nr - 2), t = x - i, W = this.W, p = this.prow;
    for (let j = 0; j < this.nprof; j++) p[j] = (1 - t) * W[j * nr + i] + t * W[j * nr + i + 1];
    for (let m = 0; m < this.M; m++) {
      const a = this.n[m] * th;
      dst[m] = p[this.prof[m]] * (this.kind[m] ? Math.sin(a) : Math.cos(a));
    }
    return dst;
  }

  strike(r, th, v) {
    this.shape(r, th, this.phis);
    let ws = 0;
    let alpha = 0;
    const b1 = this.c[4];
    for (let m = 0; m < this.M; m++) { ws += this.phis[m] * this.q[m]; alpha += this.phis[m] ** 2 * b1[m]; }
    Object.assign(this.stick, { active: true, y: ws, v, t: 0, alpha: alpha + this.k * this.k / STICK_MASS });
    this.cross();
  }

  // Pad velocity change per unit stick force, so one sample can solve the stick before the pad.
  cross() {
    const b2 = this.c[5], M = this.M;
    for (let i = 0; i < NP; i++) {
      let s = 0;
      for (let m = 0; m < M; m++) s += this.padT[m * NP + i] * b2[m] * this.phis[m];
      this.cp[i] = s;
    }
  }

  finger(r, th) {
    const x0 = r * Math.cos(th), y0 = r * Math.sin(th), pts = [[x0, y0]];
    for (let i = 0; i < PAD_RING; i++) {
      const a = 2 * Math.PI * i / PAD_RING;
      pts.push([x0 + PAD_RADIUS * Math.cos(a), y0 + PAD_RADIUS * Math.sin(a)]);
    }
    pts.forEach(([x, y], i) => this.shape(Math.hypot(x, y), Math.atan2(y, x), this.pad[i]));
    // Modes are sorted by frequency, so the pad acts on the prefix [0, MP).
    let MP = 0;
    while (MP < this.M && this.f[MP] < this.padFmax) MP++;
    this.MP = MP;
    for (const p of this.pad) p.fill(0, MP);
    for (let i = 0; i < NP; i++) for (let m = 0; m < this.M; m++) this.padT[m * NP + i] = this.pad[i][m];
    this.cross();
    const cf = this.cf = PAD_DAMPING / NP, b2 = this.c[5], M = this.M;
    // Solve (I + cf G) F = cf v for pad forces, where G[i][j] = sum pad_i pad_j b2.
    const G = new Float64Array(NP * 2 * NP);
    for (let i = 0; i < NP; i++) {
      for (let j = 0; j < NP; j++) {
        let s = 0; const a = this.pad[i], b = this.pad[j];
        for (let m = 0; m < M; m++) s += a[m] * b[m] * b2[m];
        G[i * 2 * NP + j] = (i === j ? 1 : 0) + cf * s;
      }
      G[i * 2 * NP + NP + i] = 1;
    }
    for (let col = 0; col < NP; col++) {  // Gauss-Jordan. G is SPD, so no pivoting.
      const d = G[col * 2 * NP + col];
      for (let j = 0; j < 2 * NP; j++) G[col * 2 * NP + j] /= d;
      for (let i = 0; i < NP; i++) if (i !== col) {
        const fct = G[i * 2 * NP + col];
        for (let j = 0; j < 2 * NP; j++) G[i * 2 * NP + j] -= fct * G[col * 2 * NP + j];
      }
    }
    for (let i = 0; i < NP; i++) for (let j = 0; j < NP; j++) this.padInv[i * NP + j] = G[i * 2 * NP + NP + j];
    this.padOn = true;
  }

  lift() { this.padOn = false; }

  // Solve F = kh max(d - alpha F, 0)^1.5 for F >= 0.
  contact(d0, alpha) {
    if (d0 <= 0) return 0;
    let lo = 0, hi = d0 / alpha, F = Math.min(KH * d0 ** 1.5, hi);
    for (let it = 0; it < 30; it++) {
      const d = d0 - alpha * F, g = F - KH * d ** 1.5;
      if (g > 0) hi = F; else lo = F;
      const Fn = F - g / (1 + 1.5 * KH * alpha * Math.sqrt(d));
      F = Fn > lo && Fn < hi ? Fn : 0.5 * (lo + hi);
      if (Math.abs(g) < 1e-9 * (1 + F)) break;
    }
    return F;
  }

  // Plan the next CTL samples of band-energy exchange. See modal.cascade.
  cascade() {
    const { M, nband, band, q, qd, w2, count, cq, cqd } = this;
    const E = new Float64Array(nband), out = new Float64Array(nband), inc = new Float64Array(nband);
    for (let m = 0; m < M; m++) E[band[m]] += 0.5 * (qd[m] * qd[m] + w2[m] * q[m] * q[m]);
    const dt = CTL * this.k;
    for (let b = 0; b < nband - 1; b++) {
      if (!count[b] || !count[b + 1]) continue;
      const e0 = E[b] / count[b], e1 = E[b + 1] / count[b + 1];
      let fl = this.kappa * dt * count[b] * (e0 ** (1 + PEXP) - e1 ** (1 + PEXP));
      if (fl > 0) { fl = Math.min(fl, 0.25 * E[b]); out[b] += fl; inc[b + 1] += fl; }
      else { fl = Math.min(-fl, 0.25 * E[b + 1]); out[b + 1] += fl; inc[b] += fl; }
    }
    const dfac = new Float64Array(nband).fill(1);
    for (let b = 0; b < nband; b++) if (out[b] > 0) dfac[b] = (1 - out[b] / E[b]) ** (0.5 / CTL);
    const Aa = new Float64Array(nband), Bq = new Float64Array(nband);
    for (let m = 0; m < M; m++) {
      const b = band[m];
      this.decay[m] = dfac[b];
      if (inc[b] > 0) {
        cqd[m] = gauss(); cq[m] = gauss() / Math.sqrt(w2[m]);
        Aa[b] += cqd[m] * cqd[m] + w2[m] * cq[m] * cq[m];
        Bq[b] += cqd[m] * qd[m] + w2[m] * cq[m] * q[m];
      } else { cq[m] = 0; cqd[m] = 0; }
    }
    const g = new Float64Array(nband);
    for (let b = 0; b < nband; b++)
      if (inc[b] > 0 && Aa[b] > 0) g[b] = (-Bq[b] + Math.sqrt(Bq[b] * Bq[b] + 2 * Aa[b] * inc[b])) / Aa[b];
    for (let m = 0; m < M; m++) this.gain[m] = g[band[m]] / CTL;
  }

  // Free update of modes [m0, m1) over samples [t0, t1), adding pickup velocity to L and R.
  free(L, R, t0, t1, m0 = 0, m1 = this.M) {
    const [a11, a12, a21, a22] = this.c, { q, qd, decay, gain, cq, cqd, M } = this;
    const o0 = this.out[0], o1 = this.out[1];
    for (let m = m0; m < m1; m++) {
      let x = q[m], v = qd[m];
      const c11 = a11[m], c12 = a12[m], c21 = a21[m], c22 = a22[m], dc = decay[m], g = gain[m];
      const p0 = o0[m], p1 = o1[m];
      if (g !== 0) {
        let y = cq[m], u = cqd[m];
        for (let t = t0; t < t1; t++) {
          const yn = c11 * y + c12 * u; u = c21 * y + c22 * u; y = yn;
          const xn = (c11 * x + c12 * v + g * y) * dc; v = (c21 * x + c22 * v + g * u) * dc; x = xn;
          L[t] += p0 * v; R[t] += p1 * v;
        }
        cq[m] = y; cqd[m] = u;
      } else {
        for (let t = t0; t < t1; t++) {
          const xn = (c11 * x + c12 * v) * dc; v = (c21 * x + c22 * v) * dc; x = xn;
          L[t] += p0 * v; R[t] += p1 * v;
        }
      }
      q[m] = x; qd[m] = v;
    }
  }

  // Samples [t0, t1) with the stick and finger solved implicitly after each free update.
  // Two passes over the modes per sample: free update with the contact and pad
  // readings, then the contact and pad forces with the pickup readings.
  // Modes [0, m1) only. The stick needs every mode, the pad only [0, MP).
  slow(L, R, t0, t1, m1) {
    const [a11, a12, a21, a22, b1, b2] = this.c;
    const { q, qd, decay, gain, cq, cqd, M, MP, k, phis, padT, vp, F, cp, padInv } = this;
    const o0 = this.out[0], o1 = this.out[1], st = this.stick, padOn = this.padOn, cf = this.cf;
    for (let t = t0; t < t1; t++) {
      const sOn = st.active;
      let ws = 0, v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0, v6 = 0;
      for (let m = 0; m < m1; m++) {
        let x = q[m], v = qd[m];
        const g = gain[m];
        let xn = a11[m] * x + a12[m] * v; v = a21[m] * x + a22[m] * v; x = xn;
        if (g !== 0) {
          const y = cq[m], u = cqd[m];
          const yn = a11[m] * y + a12[m] * u, un = a21[m] * y + a22[m] * u;
          cq[m] = yn; cqd[m] = un; x += g * yn; v += g * un;
        }
        x *= decay[m]; v *= decay[m];
        q[m] = x; qd[m] = v;
        if (sOn) ws += phis[m] * x;
        if (padOn && m < MP) {
          const o = m * NP;
          v0 += padT[o] * v; v1 += padT[o + 1] * v; v2 += padT[o + 2] * v; v3 += padT[o + 3] * v;
          v4 += padT[o + 4] * v; v5 += padT[o + 5] * v; v6 += padT[o + 6] * v;
        }
      }
      vp[0] = v0; vp[1] = v1; vp[2] = v2; vp[3] = v3; vp[4] = v4; vp[5] = v5; vp[6] = v6;
      let Fs = 0;
      if (sOn) {
        Fs = this.contact(st.y + k * st.v - ws, st.alpha);
        st.v -= k * Fs / STICK_MASS; st.y += k * st.v; st.t += k;
        if (Fs === 0 && (st.v < 0 || st.t > 0.05)) st.active = false;
      }
      if (padOn) {
        for (let i = 0; i < NP; i++) vp[i] = cf * (vp[i] + Fs * cp[i]);
        for (let i = 0; i < NP; i++) {
          let s = 0;
          for (let j = 0; j < NP; j++) s += padInv[i * NP + j] * vp[j];
          F[i] = s;
        }
      }
      let l = 0, r = 0;
      const F0 = F[0], F1 = F[1], F2 = F[2], F3 = F[3], F4 = F[4], F5 = F[5], F6 = F[6];
      for (let m = 0; m < m1; m++) {
        let g = Fs * phis[m];
        if (padOn && m < MP) {
          const o = m * NP;
          g -= padT[o] * F0 + padT[o + 1] * F1 + padT[o + 2] * F2 + padT[o + 3] * F3
             + padT[o + 4] * F4 + padT[o + 5] * F5 + padT[o + 6] * F6;
        }
        q[m] += b1[m] * g;
        const v = qd[m] += b2[m] * g;
        l += o0[m] * v; r += o1[m] * v;
      }
      L[t] += l; R[t] += r;
    }
  }

  render(L, R) {
    const n = L.length;
    for (let t = 0; t < n;) {
      if (this.since >= CTL) { this.cascade(); this.since = 0; }
      const t1 = Math.min(n, t + CTL - this.since);
      if (this.stick.active) {
        this.slow(L, R, t, t1, this.M);
      } else if (this.padOn) {
        this.slow(L, R, t, t1, this.MP);
        this.free(L, R, t, t1, this.MP, this.M);
      } else {
        this.free(L, R, t, t1);
      }
      this.since += t1 - t; t = t1;
    }
  }
}

// IEEE float16 bits to a number.
function half(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
  if (e === 0) return s * f * 2 ** -24;
  if (e === 31) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * 2 ** (e - 15);
}

let spare = null;
function gauss() {
  if (spare !== null) { const s = spare; spare = null; return s; }
  let u = 0; while (u === 0) u = Math.random();
  const v = Math.random(), r = Math.sqrt(-2 * Math.log(u));
  spare = r * Math.sin(2 * Math.PI * v);
  return r * Math.cos(2 * Math.PI * v);
}

if (typeof registerProcessor === 'function') {
  registerProcessor('cymbal', class extends AudioWorkletProcessor {
    constructor() {
      super();
      this.eng = null; this.gain = 0.12;
      this.L = new Float64Array(128); this.R = new Float64Array(128);
      this.port.onmessage = ({ data: d }) => {
        if (d.type === 'bank') this.eng = new Engine(d.buf, sampleRate);
        else if (!this.eng) return;
        else if (d.type === 'strike') this.eng.strike(d.r * A, d.th, d.v);
        else if (d.type === 'finger') this.eng.finger(d.r * A, d.th);
        else if (d.type === 'lift') this.eng.lift();
      };
    }
    process(_, outputs) {
      const out = outputs[0], n = out[0].length;
      if (!this.eng) return true;
      if (this.L.length !== n) { this.L = new Float64Array(n); this.R = new Float64Array(n); }
      this.L.fill(0); this.R.fill(0);
      this.eng.render(this.L, this.R);
      let peak = 0;
      for (let t = 0; t < n; t++) {
        out[0][t] = Math.tanh(this.gain * this.L[t]);
        if (out[1]) out[1][t] = Math.tanh(this.gain * this.R[t]);
        peak = Math.max(peak, Math.abs(this.L[t]));
      }
      this.port.postMessage(peak * this.gain);
      return true;
    }
  });
} else if (typeof module !== 'undefined') {
  module.exports = { Engine };
}
