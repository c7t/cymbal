// Real-time modal cymbal, a port of modal.py to an AudioWorklet.
// Every mode is an exactly stepped damped oscillator. A strike is a stick on a
// Hertz spring and a held finger is a pad of point dampers, both solved
// implicitly each sample. A band-energy cascade stands in for the nonlinearity.
//
// With a dsp.wasm instance, the state arrays live in its memory as float32
// and its kernels run free() and slow(). Without one, the JS methods do, in
// float64. The setup and the cascade are shared.

let A = 0;                 // radius in m, from the bank
const CTL = 32;            // cascade control interval, samples
const KAPPA = 153, PEXP = 0.5, CHI = 4000, REXP = 1, BAND_LO = 100.0;
const STICK_MASS = 0.002, KH = 5e9;
const PAD_RING = 6,  // slow() unrolls the pad's 1 + PAD_RING = 7 points
      PAD_RADIUS = 0.03, PAD_DAMPING = 1000.0;
// The pad touches modes below PAD_FMAX. The cascade drains the rest into them.
const PAD_FMAX = 6000;
const NP = 1 + PAD_RING;
// Below this total mode energy the cymbal is about 100 dB under a medium strike,
// and render() stops stepping modes until the next strike or touch.
const SLEEP_E = 1e-12;
const GTAB = 8192;  // a power of 2
const MAXN = 4096;  // samples per render call, matching dsp.c
// Array ids for dsp.c's ptr().
const ARR = ['a11', 'a12', 'a21', 'a22', 'b1', 'b2', 'k11', 'k12', 'k21', 'k22', 'q', 'qd', 'decay', 'gain', 'cq', 'cqd', 'o0', 'o1', 'phis'];
const PAD0 = ARR.length, OUTL = PAD0 + NP, OUTR = OUTL + 1, STICK = OUTL + 2, PADINV = OUTL + 3, CROSS = OUTL + 4, CF = OUTL + 5;
const BAND = OUTL + 6, W2 = OUTL + 7, WINV = OUTL + 8, GTABV = OUTL + 9, BANDV = OUTL + 10, MAXB = 64;
// Rows of the per-band array, as in dsp.c.
const BE = 0, BINC = 1, BDFAC = 2, BA = 3, BB = 4, BG = 5, BJ = 6;
// stick[] fields
const SY = 0, SV = 1, ST = 2, SALPHA = 3, SON = 4, SMASS = 5, SKH = 6;

class Engine {
  constructor(buf, fs, wasm = null, seed = (Math.random() * 2 ** 32) >>> 0) {
    const h = new Int32Array(buf, 0, 4);
    const M = this.M = h[0], np_ = h[1], nr = this.nr = h[2], nout = h[3];
    A = new Float32Array(buf, 16, 1)[0];
    if (wasm && M % 4) wasm = null;  // the kernels step modes in fours
    this.wasm = wasm;
    // Mode arrays are float32 in dsp.c, the band index int32, and the rest float64.
    const arrayType = id => id === BAND ? Int32Array : id < OUTL || (id >= W2 && id <= GTABV) ? Float32Array : Float64Array;
    const view = (id, n) => !wasm ? new (id === BAND ? Int32Array : Float64Array)(n)
      : new (arrayType(id))(wasm.memory.buffer, wasm.ptr(id), n);
    this.rand = mulberry32(seed); this.spare = null;
    // Gaussians for the cascade's carriers, read at a random offset and odd stride on each
    // call. Drawing millions per second with Box-Muller took most of the render time.
    this.gtab = view(GTABV, GTAB);
    for (let i = 0; i < GTAB; i++) this.gtab[i] = this.gauss();
    let o = 20;
    const f32 = (n) => { const a = new Float32Array(buf, o, n); o += 4 * n; return a; };
    const f = f32(M), sigma = f32(M), n = f32(M), kind = f32(M), prof = f32(M), rot = f32(M);
    const outs = Array.from({ length: nout }, () => f32(M));
    const h16 = new Uint16Array(buf, o, np_ * nr);
    this.W = Float32Array.from(h16, half);
    this.n = Int32Array.from(n); this.kind = Int32Array.from(kind); this.prof = Int32Array.from(prof);
    this.rot = Float64Array.from(rot);
    this.nprof = np_;
    this.prow = new Float64Array(np_);
    const k = this.k = 1 / fs;
    const c = this.c = Array.from({ length: 6 }, (_, i) => view(i, M));
    this.w2 = view(W2, M); this.winv = view(WINV, M);
    this.band = view(BAND, M);
    this.bv = wasm ? Array.from({ length: 7 }, (_, i) => new Float64Array(wasm.memory.buffer, wasm.ptr(BANDV) + 8 * MAXB * i, MAXB)) : null;
    let nb = 0;
    for (let m = 0; m < M; m++) {
      const w0 = 2 * Math.PI * f[m], s = sigma[m];
      const wd = Math.sqrt(Math.max(w0 * w0 - s * s, 1e-12));
      const e = Math.exp(-s * k), cs = Math.cos(wd * k), sn = Math.sin(wd * k);
      const a11 = e * (cs + s / wd * sn), a22 = e * (cs - s / wd * sn);
      // dsp.c takes the diagonal minus one, which float32 holds to full precision.
      c[0][m] = wasm ? a11 - 1 : a11; c[3][m] = wasm ? a22 - 1 : a22;
      c[1][m] = e * sn / wd; c[2][m] = -e * w0 * w0 / wd * sn;
      c[4][m] = (1 - a11) / (w0 * w0); c[5][m] = e * sn / wd;
      this.w2[m] = w0 * w0; this.winv[m] = 1 / w0;
      this.band[m] = Math.max(Math.floor(3 * Math.log2(Math.max(f[m], 1) / BAND_LO)), 0);
      nb = Math.max(nb, this.band[m] + 1);
    }
    this.nband = nb;
    if (nb > MAXB) throw new Error(`${nb} bands, more than dsp.c holds`);
    this.padFmax = PAD_FMAX; this.f = f;
    this.count = new Float64Array(nb);
    for (let m = 0; m < M; m++) this.count[this.band[m]]++;
    for (const [i, name] of ARR.entries()) if (i >= 6) this[name] = view(i, M);
    this.decay.fill(1);
    this.kc = [this.k11, this.k12, this.k21, this.k22];
    this.unturn();
    // Pickup velocity, left and right, as weights on each mode's velocity. See web/export.py.
    this.o0.set(outs[0]); this.o1.set(outs[nout > 1 ? 1 : 0]);
    this.out = [this.o0, this.o1];
    this.L = view(OUTL, MAXN); this.R = view(OUTR, MAXN);
    this.stick = view(STICK, 8);
    this.stick[SMASS] = STICK_MASS; this.stick[SKH] = KH;
    this.pad = Array.from({ length: NP }, (_, i) => view(PAD0 + i, M));
    this.padInv = view(PADINV, NP * NP);
    this.cp = view(CROSS, NP);
    this.cfArr = view(CF, 1);
    this.padT = new Float64Array(M * NP);  // pad shapes interleaved by mode, for the JS path
    this.vp = new Float64Array(NP);
    this.padOn = false; this.cf = 0; this.MP = 0;
    this.wv = new Float64Array(NP); this.F = new Float64Array(NP);
    this.since = 0;
    this.kappa = KAPPA;
    this.asleep = false;
  }

  // Mode shapes at one point.
  shape(r, th, dst = new Float64Array(this.M)) {
    const nr = this.nr, x = Math.min(r, A) / A * (nr - 1);
    const i = Math.min(Math.floor(x), nr - 2), t = x - i, W = this.W, p = this.prow;
    for (let j = 0; j < this.nprof; j++) p[j] = (1 - t) * W[j * nr + i] + t * W[j * nr + i + 1];
    for (let m = 0; m < this.M; m++) {
      const a = this.n[m] * (th - this.rot[m]);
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
    const st = this.stick;
    st[SON] = 1; st[SY] = ws; st[SV] = v; st[ST] = 0; st[SALPHA] = alpha + this.k * this.k / STICK_MASS;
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
    this.MP = MP = Math.min(Math.ceil(MP / 4) * 4, this.M);  // a multiple of 4, for dsp.c
    for (const p of this.pad) p.fill(0, MP);
    for (let i = 0; i < NP; i++) for (let m = 0; m < this.M; m++) this.padT[m * NP + i] = this.pad[i][m];
    this.cross();
    const cf = this.cf = this.cfArr[0] = PAD_DAMPING / NP, b2 = this.c[5], M = this.M;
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

  gauss() {
    if (this.spare !== null) { const s = this.spare; this.spare = null; return s; }
    let u = 0; while (u === 0) u = this.rand();
    const v = this.rand(), r = Math.sqrt(-2 * Math.log(u));
    this.spare = r * Math.sin(2 * Math.PI * v);
    return r * Math.cos(2 * Math.PI * v);
  }

  // Step every mode by its plain step matrix, with no phase turn.
  unturn() { for (let i = 0; i < 4; i++) this.kc[i].set(this.c[i].subarray(0, this.M)); }

  // Silence the cymbal: no motion, no cascade plan, stick and pad off.
  reset() {
    for (const a of [this.q, this.qd, this.cq, this.cqd, this.gain]) a.fill(0);
    this.decay.fill(1); this.unturn();
    this.stick[SON] = 0; this.padOn = false; this.since = 0;
  }

  // Play a strike and a choke, then reset. The JIT optimizes JS and WASM only
  // once they run hot, and the first strike would otherwise miss its deadline.
  warm() {
    this.strike(0.92 * A, 0, 10);
    for (let i = 0; i < 40; i++) this.render(128);
    this.finger(A, 1.2);
    for (let i = 0; i < 40; i++) this.render(128);
    this.reset();
  }

  state() { return this.stick[SON] ? 'strike' : this.padOn ? 'choke' : this.asleep ? 'asleep' : 'free'; }

  // Solve F = kh max(d - alpha F, 0)^1.5 for F >= 0.
  contact(d0, alpha) {
    if (d0 <= 0) return 0;
    let lo = 0, hi = d0 / alpha, F = Math.min(KH * d0 * Math.sqrt(d0), hi);
    for (let it = 0; it < 30; it++) {
      // Rounding can leave d just below zero at F = hi, and d ** 1.5 would be NaN.
      const d = Math.max(d0 - alpha * F, 0), g = F - KH * d * Math.sqrt(d);
      if (Math.abs(g) < 1e-9 * (1 + F)) break;
      if (g > 0) hi = F; else lo = F;
      const Fn = F - g / (1 + 1.5 * KH * alpha * Math.sqrt(d));
      F = Fn > lo && Fn < hi ? Fn : 0.5 * (lo + hi);
    }
    return F;
  }

  // Plan the next CTL samples of band-energy exchange. See modal.cascade.
  cascade() {
    const { M, nband, band, q, qd, w2, count, cq, cqd } = this, w = this.wasm, bv = this.bv;
    // Per-mode loops run in dsp.c when it is loaded. The per-band decisions stay here.
    const E = w ? bv[BE] : new Float64Array(nband);
    const inc = w ? bv[BINC].fill(0, 0, nband) : new Float64Array(nband);
    const dfac = w ? bv[BDFAC].fill(1, 0, nband) : new Float64Array(nband).fill(1);
    const out = new Float64Array(nband);
    if (w) w.cascade_energy(M, nband);
    else for (let m = 0; m < M; m++) {
      const em = 0.5 * (qd[m] * qd[m] + w2[m] * q[m] * q[m]);
      // Zero modes that have died away before float32 reaches subnormals, which are slow on x86.
      if (em < 1e-30) { q[m] = 0; qd[m] = 0; } else E[band[m]] += em;
    }
    let total = 0;
    for (let b = 0; b < nband; b++) total += E[b];
    if (!this.stick[SON] && !this.padOn && total < SLEEP_E) {
      this.reset(); this.asleep = true; return;
    }
    const dt = CTL * this.k;
    for (let b = 0; b < nband - 1; b++) {
      if (!count[b] || !count[b + 1]) continue;
      const e0 = E[b] / count[b], e1 = E[b + 1] / count[b + 1];
      let fl = this.kappa * dt * count[b] * (e0 ** (1 + PEXP) - e1 ** (1 + PEXP));
      if (fl > 0) { fl = Math.min(fl, 0.25 * E[b]); out[b] += fl; inc[b + 1] += fl; }
      else { fl = Math.min(-fl, 0.25 * E[b + 1]); out[b + 1] += fl; inc[b] += fl; }
    }
    for (let b = 0; b < nband; b++) if (out[b] > 0) dfac[b] = (1 - out[b] / E[b]) ** (0.5 / CTL);
    const mask = GTAB - 1, stride = 1 + 2 * Math.floor(this.rand() * (GTAB / 2));
    let i1 = Math.floor(this.rand() * GTAB), i2 = Math.floor(this.rand() * GTAB);
    const Aa = w ? bv[BA] : new Float64Array(nband), Bq = w ? bv[BB] : new Float64Array(nband);
    if (w) w.cascade_plan(M, nband, i1, i2, stride);
    else {
      const gt = this.gtab;
      for (let m = 0; m < M; m++) {
        const b = band[m];
        this.decay[m] = dfac[b];
        if (inc[b] > 0) {
          i1 = (i1 + stride) & mask; i2 = (i2 + stride) & mask;
          cqd[m] = gt[i1]; cq[m] = gt[i2] * this.winv[m];
          Aa[b] += cqd[m] * cqd[m] + w2[m] * cq[m] * cq[m];
          Bq[b] += cqd[m] * qd[m] + w2[m] * cq[m] * q[m];
        } else { cq[m] = 0; cqd[m] = 0; }
      }
    }
    const g = w ? bv[BG] : new Float64Array(nband);
    for (let b = 0; b < nband; b++) {
      g[b] = 0;
      if (inc[b] > 0 && Aa[b] > 0) {
        // The root of 0.5 A g^2 + B g = inc nearest zero, the smallest kick that delivers
        // inc, in a form that doesn't cancel.
        const D = Math.sqrt(Bq[b] * Bq[b] + 2 * Aa[b] * inc[b]);
        g[b] = 2 * inc[b] / (Bq[b] >= 0 ? Bq[b] + D : Bq[b] - D) / CTL;
      }
    }
    if (w) w.cascade_gain(M);
    else for (let m = 0; m < M; m++) this.gain[m] = g[band[m]];
    // Phase steps, as in modal.cascade, folded into each mode's step matrix.
    const sj = w ? bv[BJ] : new Float64Array(nband);
    for (let b = 0; b < nband; b++) sj[b] = E[b] > 0 ? Math.sqrt(2 * CHI * (E[b] / count[b]) ** REXP * dt) / CTL : 0;
    const ij = Math.floor(this.rand() * GTAB);
    if (w) w.cascade_jitter(M, ij, stride);
    else {
      const [a11, a12, a21, a22] = this.c, [k11, k12, k21, k22] = this.kc, gt = this.gtab;
      for (let m = 0, i = ij; m < M; m++) {
        const s = sj[band[m]];
        if (s === 0) { k11[m] = a11[m]; k12[m] = a12[m]; k21[m] = a21[m]; k22[m] = a22[m]; continue; }
        i = (i + stride) & mask;
        const j = gt[i] * s, jw = j * this.winv[m], jv = j / this.winv[m];
        k11[m] = a11[m] + jw * a21[m]; k12[m] = a12[m] + jw * a22[m];
        k21[m] = a21[m] - jv * a11[m]; k22[m] = a22[m] - jv * a12[m];
        this.decay[m] /= Math.sqrt(1 + j * j);
      }
    }
  }

  // Free update of modes [m0, m1) over samples [t0, t1), adding pickup velocity to L and R.
  free(L, R, t0, t1, m0 = 0, m1 = this.M) {
    const [a11, a12, a21, a22] = this.kc, { q, qd, decay, gain, cq, cqd, M } = this;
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
    const [a11, a12, a21, a22] = this.kc, b1 = this.c[4], b2 = this.c[5];
    const { q, qd, decay, gain, cq, cqd, M, MP, k, phis, padT, vp, F, cp, padInv } = this;
    const o0 = this.out[0], o1 = this.out[1], st = this.stick, padOn = this.padOn, cf = this.cf;
    for (let t = t0; t < t1; t++) {
      const sOn = st[SON] !== 0;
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
        Fs = this.contact(st[SY] + k * st[SV] - ws, st[SALPHA]);
        st[SV] -= k * Fs / STICK_MASS; st[SY] += k * st[SV]; st[ST] += k;
        if (Fs === 0 && (st[SV] < 0 || st[ST] > 0.05)) st[SON] = 0;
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

  // Render n samples into this.L and this.R.
  render(n) {
    const L = this.L, R = this.R;
    L.fill(0, 0, n); R.fill(0, 0, n);
    if (this.asleep) {
      if (!this.stick[SON] && !this.padOn) return;
      this.asleep = false;
    }
    for (let t = 0; t < n;) {
      if (this.since >= CTL) { this.cascade(); this.since = 0; }
      const t1 = Math.min(n, t + CTL - this.since), w = this.wasm;
      if (this.stick[SON]) {
        if (w) w.slow(this.M, t, t1, +this.padOn, this.MP, this.k); else this.slow(L, R, t, t1, this.M);
      } else if (this.padOn) {
        if (w) { w.slow(this.MP, t, t1, 1, this.MP, this.k); w.free_modes(this.MP, this.M, t, t1); }
        else { this.slow(L, R, t, t1, this.MP); this.free(L, R, t, t1, this.MP, this.M); }
      } else {
        if (w) w.free_modes(0, this.M, t, t1); else this.free(L, R, t, t1);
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

function mulberry32(a) {
  return () => {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Instantiate dsp.wasm from its bytes or a compiled module. Null where WASM or SIMD is missing.
function instantiate(wasm) {
  if (!wasm) return null;
  try {
    const mod = wasm instanceof WebAssembly.Module ? wasm : new WebAssembly.Module(wasm);
    return new WebAssembly.Instance(mod, {}).exports;
  } catch (e) {
    if (e instanceof WebAssembly.CompileError || e instanceof WebAssembly.LinkError) return null;
    throw e;
  }
}

// Time per render call against its real-time budget, by engine state.
class Stats {
  constructor() { this.by = {}; }
  add(state, ms, budget) {
    const s = this.by[state] ??= { n: 0, ms: 0, max: 0, over: 0, hist: new Array(24).fill(0) };
    const x = ms / budget;
    s.n++; s.ms += ms; s.max = Math.max(s.max, x); if (x > 1) s.over++;
    s.hist[Math.min(Math.floor(x * 8), 23)]++;  // bins of 1/8 of the budget
  }
}

// Time each phase of a scripted performance, in units of real time.
// onPhase(name, speed) hears each result as it comes.
function bench(buf, fs, wasm, onPhase = () => {}) {
  const e = new Engine(buf, fs, wasm, 1), n = 128, out = {};
  e.warm();
  const run = (name, sec) => {
    const blocks = Math.round(sec * fs / n), t0 = performance.now();
    for (let i = 0; i < blocks; i++) e.render(n);
    out[name] = +(blocks * n / fs / ((performance.now() - t0) / 1000)).toFixed(2);
    onPhase(name, out[name]);
  };
  run('idle', 0.1);
  e.strike(0.92 * A, 0, 10); run('strike', 0.05); run('ring', 0.25);  // the stick stays on for its 50 ms cap
  e.finger(A, 1.2); run('choke', 0.15); e.lift(); run('ring after', 0.15);
  return out;
}

if (typeof registerProcessor === 'function') {
  const clock = globalThis.performance?.now ? () => performance.now() : () => Date.now();
  const timer = globalThis.performance?.now ? 'performance.now' : 'Date.now';
  registerProcessor('cymbal', class extends AudioWorkletProcessor {
    constructor() {
      super();
      this.eng = null; this.gain = 0.12; this.stats = new Stats();
      this.win = 0; this.winMs = 0; this.peak = 0;
      const log = msg => this.port.postMessage({ type: 'log', msg });
      log('processor constructed');
      this.port.onmessage = ({ data: d }) => {
        try { this.receive(d, log); } catch (e) { log(`error: ${e?.stack ?? e}`); throw e; }
      };
    }
    receive(d, log) {
      if (d.type === 'bank') {
        log(`bank received, ${d.buf.byteLength} bytes, wasm ${d.wasm ? d.wasm.byteLength : 'none'}`);
        let t = clock();
        const w = d.engine === 'js' ? null : instantiate(d.wasm);
        log(`wasm ${w ? 'instantiated' : 'unavailable'} in ${Math.round(clock() - t)} ms`);
        t = clock();
        this.eng = new Engine(d.buf, sampleRate, w);
        log(`engine built in ${Math.round(clock() - t)} ms`);
        t = clock();
        this.eng.warm();
        log(`warmed in ${Math.round(clock() - t)} ms`);
        this.port.postMessage({ type: 'engine', engine: w ? 'wasm' : 'js', modes: this.eng.M });
      }
      else if (d.type === 'stats') this.port.postMessage({ type: 'stats', timer, by: this.stats.by });
      else if (!this.eng) return;
      else if (d.type === 'strike') this.eng.strike(d.r * A, d.th, d.v);
      else if (d.type === 'finger') this.eng.finger(d.r * A, d.th);
      else if (d.type === 'lift') this.eng.lift();
    }
    process(_, outputs) {
      const out = outputs[0], n = out[0].length;
      if (!this.eng || n > MAXN) return true;
      const state = this.eng.state(), t0 = clock();
      this.eng.render(n);
      const ms = clock() - t0, budget = 1000 * n / sampleRate, L = this.eng.L, R = this.eng.R;
      let peak = 0;
      for (let t = 0; t < n; t++) {
        out[0][t] = Math.tanh(this.gain * L[t]);
        if (out[1]) out[1][t] = Math.tanh(this.gain * R[t]);
        peak = Math.max(peak, Math.abs(L[t]));
      }
      this.stats.add(state === 'free' ? (peak > 1e-3 ? 'ring' : 'quiet') : state, ms, budget);
      this.peak = Math.max(this.peak, peak * this.gain); this.winMs += ms;
      if (++this.win === 16) {
        this.port.postMessage({ type: 'meter', peak: this.peak, load: this.winMs / (16 * budget) });
        this.win = 0; this.winMs = 0; this.peak = 0;
      }
      return true;
    }
  });
} else if (typeof WorkerGlobalScope !== 'undefined') {
  // Run as a Web Worker: benchmark both engines off the audio thread.
  // Each result posts as it comes, so a caller that gives up still has the earlier ones.
  postMessage({ log: 'worker loaded' });
  onmessage = ({ data: d }) => {
    postMessage({ log: 'worker received bank' });
    const engines = [['js', null]], w = instantiate(d.wasm);
    postMessage({ log: `worker wasm ${w ? 'instantiated' : 'unavailable'}` });
    if (w) engines.push(['wasm', w]);
    for (const [name, inst] of engines) {
      postMessage({ start: name });
      bench(d.buf, d.fs, inst, (phase, x) => postMessage({ engine: name, phase, x }));
    }
    postMessage({ done: true });
  };
} else if (typeof module !== 'undefined') {
  module.exports = { Engine, bench, instantiate };
}
