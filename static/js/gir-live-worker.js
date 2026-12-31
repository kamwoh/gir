/* GiR In-Browser Neural Engine (Zero-Dependency Full-GPU WebGPU WGSL + WASM SIMD128 Worker)
 * Supports:
 *   - GiR-B (DiT-B Prior 131M + 80-ep Multi-Grid DiT-B/16 Renderer 130M, 2.31 FID, dim=768, state_dim=384)
 *
 * WebGPU runs all 12 SandwichDiTBlocks + final head in ONE GPUCommandEncoder submission
 * (1 readback per model forward pass instead of 50).
 * CPU fallback uses an inlined 1.2 KB WASM SIMD128 int8 kernel with one dedicated
 * WebAssembly.Instance per model (each < 160 MB, well within the 256 MB WASM limit).
 */
"use strict";

// Inlined WASM SIMD128 int8 linear kernel (1268 bytes)
const GIR_SIMD128_WASM_B64 = "AGFzbQEAAAABDQFgCX9/f39/f39/fwADAgEABQYBAYACgCAHGgIGbWVtb3J5AgANbGluZWFyX2k4X2YzMgAACrIJAa8JAxF/Bn0KeyAHQXBxIQwgBUF8cSENIAdBAnQhDiAGQQJ0IQ9BACEJAkADQCAJIAZPDQEgASAJIAdsaiEQIAIgCUECdGoqAgAhGiAIBH0gAyAJQQJ0aioCAAVDAAAAAAshGyAEIAlBAnRqIRdBACEKAkADQCAKIA1PDQEgACAKIA5saiIRIA5qIhIgDmoiEyAOaiEU/QwAAAAAAAAAAAAAAAAAAAAAISD9DAAAAAAAAAAAAAAAAAAAAAAhIf0MAAAAAAAAAAAAAAAAAAAAACEi/QwAAAAAAAAAAAAAAAAAAAAAISNBACELAkADQCALIAxPDQEgECALav0AAgAiJP2HASIl/acB/foBISYgJf2oAf36ASEnICT9iAEiJf2nAf36ASEoICX9qAH9+gEhKSALQQJ0IRYgESAWaiEYICAgGP0AAgAgJv3mAf3kASAY/QACECAn/eYB/eQBIBj9AAIgICj95gH95AEgGP0AAjAgKf3mAf3kASEgIBIgFmohGCAhIBj9AAIAICb95gH95AEgGP0AAhAgJ/3mAf3kASAY/QACICAo/eYB/eQBIBj9AAIwICn95gH95AEhISATIBZqIRggIiAY/QACACAm/eYB/eQBIBj9AAIQICf95gH95AEgGP0AAiAgKP3mAf3kASAY/QACMCAp/eYB/eQBISIgFCAWaiEYICMgGP0AAgAgJv3mAf3kASAY/QACECAn/eYB/eQBIBj9AAIgICj95gH95AEgGP0AAjAgKf3mAf3kASEjIAtBEGohCwwACwsgIP0fACAg/R8BkiAg/R8CkiAg/R8DkiEcICH9HwAgIf0fAZIgIf0fApIgIf0fA5IhHSAi/R8AICL9HwGSICL9HwKSICL9HwOSIR4gI/0fACAj/R8BkiAj/R8CkiAj/R8DkiEfAkADQCALIAdPDQEgECALaiwAACEZIAtBAnQhFiAcIBEgFmoqAgAgGbKUkiEcIB0gEiAWaioCACAZspSSIR0gHiATIBZqKgIAIBmylJIhHiAfIBQgFmoqAgAgGbKUkiEfIAtBAWohCwwACwsgFyAKIA9saiEYIBggHCAalCAbkjgCACAYIA9qIRggGCAdIBqUIBuSOAIAIBggD2ohGCAYIB4gGpQgG5I4AgAgGCAPaiEYIBggHyAalCAbkjgCACAKQQRqIQoMAAsLAkADQCAKIAVPDQEgACAKIA5saiER/QwAAAAAAAAAAAAAAAAAAAAAISBBACELAkADQCALIAxPDQEgECALav0AAgAiJP2HASIl/acB/foBISYgJf2oAf36ASEnICT9iAEiJf2nAf36ASEoICX9qAH9+gEhKSARIAtBAnRqIRggICAY/QACACAm/eYB/eQBIBj9AAIQICf95gH95AEgGP0AAiAgKP3mAf3kASAY/QACMCAp/eYB/eQBISAgC0EQaiELDAALCyAg/R8AICD9HwGSICD9HwKSICD9HwOSIRwCQANAIAsgB08NASAcIBEgC0ECdGoqAgAgECALaiwAALKUkiEcIAtBAWohCwwACwsgFyAKIA9saiAcIBqUIBuSOAIAIApBAWohCgwACwsgCUEBaiEJDAALCws=";

function decodeBase64(b64) {
  if (typeof atob === "function") {
    const bin = atob(b64);
    const u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return u8;
  }
  return new Uint8Array(Buffer.from(b64, "base64"));
}

function parseGRQ8(arrayBuffer) {
  const dv = new DataView(arrayBuffer);
  const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  if (magic !== "GRQ8") throw new Error("Invalid GRQ8 model header: " + magic);
  const headerLen = dv.getUint32(4, true);
  const headerTxt = new TextDecoder("utf-8").decode(new Uint8Array(arrayBuffer, 8, headerLen));
  const header = JSON.parse(headerTxt);
  const dataBase = 8 + headerLen;
  const tensors = {};
  for (const e of header.tensors) {
    if (e.dtype === "i8_row") {
      tensors[e.name] = {
        dtype: "i8_row",
        shape: e.shape,
        q: new Int8Array(arrayBuffer, dataBase + e.offset, e.byteLength),
        u32: new Uint32Array(arrayBuffer, dataBase + e.offset, e.byteLength >>> 2),
        scale: new Float32Array(arrayBuffer, dataBase + e.scaleOffset, e.scaleByteLength >>> 2),
      };
    } else {
      tensors[e.name] = {
        dtype: "f32",
        shape: e.shape,
        data: new Float32Array(arrayBuffer, dataBase + e.offset, e.byteLength >>> 2),
      };
    }
  }
  return { meta: header.meta, tensors, wasmEngine: null };
}

// ---------------- WASM SIMD128 Per-Model CPU Engine ----------------

let _cachedWasmModule = null;
function getWasmModule() {
  if (_cachedWasmModule !== null) return _cachedWasmModule;
  try {
    if (typeof WebAssembly === "undefined") {
      _cachedWasmModule = false;
      return false;
    }
    const bytes = decodeBase64(GIR_SIMD128_WASM_B64);
    if (!WebAssembly.validate(bytes)) {
      _cachedWasmModule = false;
      return false;
    }
    _cachedWasmModule = new WebAssembly.Module(bytes);
    return _cachedWasmModule;
  } catch (_) {
    _cachedWasmModule = false;
    return false;
  }
}

class WasmSimdModelEngine {
  constructor(wasmModule, mdl) {
    this.instance = new WebAssembly.Instance(wasmModule, {});
    this.memory = this.instance.exports.memory;
    this.linearFn = this.instance.exports.linear_i8_f32;
    this.xPtr = 0;
    this.yPtr = 8 * 1024 * 1024;
    this.cursor = 16 * 1024 * 1024;
    this.entries = new WeakMap();

    // Compute exact total weight memory up front so we grow ONCE (zero repeated reallocations).
    const align16 = (v) => (v + 15) & ~15;
    let totalBytes = this.cursor;
    const plan = [];
    for (const k of Object.keys(mdl.tensors)) {
      const wT = mdl.tensors[k];
      if (wT.dtype !== "i8_row") continue;
      if (k === "y_emb.weight") continue; // indexed by row on CPU, never passed to linear_i8_f32
      const bName = k.endsWith(".weight") ? k.slice(0, -7) + ".bias" : null;
      const bT = bName && mdl.tensors[bName] && mdl.tensors[bName].dtype === "f32" ? mdl.tensors[bName] : null;
      const wPtr = align16(totalBytes);
      totalBytes = wPtr + wT.q.byteLength;
      const scPtr = align16(totalBytes);
      totalBytes = scPtr + wT.scale.byteLength;
      let bPtr = 0;
      let hasBias = 0;
      if (bT) {
        bPtr = align16(totalBytes);
        totalBytes = bPtr + bT.data.byteLength;
        hasBias = 1;
      }
      plan.push({ wT, bT, wPtr, scPtr, bPtr, hasBias });
    }

    const curBytes = this.memory.buffer.byteLength;
    if (totalBytes > curBytes) {
      const pages = Math.ceil((totalBytes - curBytes) / 65536);
      this.memory.grow(pages);
    }

    const u8 = new Uint8Array(this.memory.buffer);
    for (const p of plan) {
      u8.set(new Uint8Array(p.wT.q.buffer, p.wT.q.byteOffset, p.wT.q.byteLength), p.wPtr);
      u8.set(new Uint8Array(p.wT.scale.buffer, p.wT.scale.byteOffset, p.wT.scale.byteLength), p.scPtr);
      if (p.hasBias) {
        u8.set(new Uint8Array(p.bT.data.buffer, p.bT.data.byteOffset, p.bT.data.byteLength), p.bPtr);
      }
      this.entries.set(p.wT, { wPtr: p.wPtr, scPtr: p.scPtr, bPtr: p.bPtr, hasBias: p.hasBias });
    }
    this.cursor = totalBytes;
  }

  linear(x, N, wTensor, out) {
    const entry = this.entries.get(wTensor);
    if (!entry) return null;
    const Out = wTensor.shape[0];
    const In = wTensor.shape[1];
    const xLen = N * In;
    const yLen = N * Out;
    if (xLen * 4 > 8 * 1024 * 1024 || yLen * 4 > 8 * 1024 * 1024) return null;

    const xView = new Float32Array(this.memory.buffer, this.xPtr, xLen);
    xView.set(x.subarray(0, xLen));
    this.linearFn(this.xPtr, entry.wPtr, entry.scPtr, entry.bPtr, this.yPtr, N, Out, In, entry.hasBias);
    const yView = new Float32Array(this.memory.buffer, this.yPtr, yLen);
    const dst = out || new Float32Array(yLen);
    dst.set(yView);
    return dst;
  }
}

function initWasmForModel(mdl) {
  if (mdl.wasmEngine) return true;
  const mod = getWasmModule();
  if (!mod) return false;
  try {
    mdl.wasmEngine = new WasmSimdModelEngine(mod, mdl);
    return true;
  } catch (_) {
    mdl.wasmEngine = false;
    return false;
  }
}

// ---------------- Math Primitives (CPU TypedArrays) ----------------

function safeSilu(x) {
  const neg = Math.min(80.0, Math.max(-80.0, -x));
  return x / (1.0 + Math.exp(neg));
}

function siluInPlace(arr) {
  for (let i = 0, n = arr.length; i < n; i++) arr[i] = safeSilu(arr[i]);
  return arr;
}

function siluCopy(arr) {
  const out = new Float32Array(arr.length);
  for (let i = 0, n = arr.length; i < n; i++) out[i] = safeSilu(arr[i]);
  return out;
}

function boundedTanh2(x) {
  return 2.0 * Math.tanh(Math.min(15.0, Math.max(-15.0, 0.5 * x)));
}

function layerNorm(x, N, D, weight, bias, out, eps = 1e-6) {
  const dst = out || new Float32Array(N * D);
  for (let t = 0; t < N; t++) {
    const off = t * D;
    let sum = 0.0;
    for (let d = 0; d < D; d++) sum += x[off + d];
    const mean = sum / D;
    let vsum = 0.0;
    for (let d = 0; d < D; d++) {
      const diff = x[off + d] - mean;
      vsum += diff * diff;
    }
    const inv = 1.0 / Math.sqrt(vsum / D + eps);
    if (weight && bias) {
      for (let d = 0; d < D; d++) dst[off + d] = (x[off + d] - mean) * inv * weight[d] + bias[d];
    } else {
      for (let d = 0; d < D; d++) dst[off + d] = (x[off + d] - mean) * inv;
    }
  }
  return dst;
}

function modulate(normed, N, D, shift, scale, out) {
  const dst = out || new Float32Array(N * D);
  for (let t = 0; t < N; t++) {
    const off = t * D;
    for (let d = 0; d < D; d++) {
      dst[off + d] = normed[off + d] * (1.0 + scale[d]) + shift[d];
    }
  }
  return dst;
}

function rmsNormRows(x, rows, D, weight, out) {
  const dst = out || new Float32Array(rows * D);
  for (let r = 0; r < rows; r++) {
    const off = r * D;
    let sq = 0.0;
    for (let d = 0; d < D; d++) {
      const v = x[off + d];
      sq += v * v;
    }
    const inv = 1.0 / Math.sqrt(sq / D + 1e-6);
    for (let d = 0; d < D; d++) dst[off + d] = x[off + d] * inv * weight[d];
  }
  return dst;
}

function linearCPU(x, N, wTensor, bTensor, out) {
  const Out = wTensor.shape[0];
  const In = wTensor.shape[1];
  const dst = out || new Float32Array(N * Out);
  const b = bTensor ? bTensor.data : null;

  if (wTensor.dtype === "i8_row") {
    const q = wTensor.q;
    const sc = wTensor.scale;
    const In8 = In & ~7;
    const N4 = N & ~3;
    for (let m = 0; m < Out; m++) {
      const wOff = m * In;
      const scale = sc[m];
      const bias = b ? b[m] : 0.0;
      let n = 0;
      for (; n < N4; n += 4) {
        const x0 = n * In, x1 = x0 + In, x2 = x1 + In, x3 = x2 + In;
        let s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        let k = 0;
        for (; k < In8; k += 8) {
          const w0 = q[wOff + k], w1 = q[wOff + k + 1], w2 = q[wOff + k + 2], w3 = q[wOff + k + 3];
          const w4 = q[wOff + k + 4], w5 = q[wOff + k + 5], w6 = q[wOff + k + 6], w7 = q[wOff + k + 7];
          s0 += x[x0 + k] * w0 + x[x0 + k + 1] * w1 + x[x0 + k + 2] * w2 + x[x0 + k + 3] * w3
              + x[x0 + k + 4] * w4 + x[x0 + k + 5] * w5 + x[x0 + k + 6] * w6 + x[x0 + k + 7] * w7;
          s1 += x[x1 + k] * w0 + x[x1 + k + 1] * w1 + x[x1 + k + 2] * w2 + x[x1 + k + 3] * w3
              + x[x1 + k + 4] * w4 + x[x1 + k + 5] * w5 + x[x1 + k + 6] * w6 + x[x1 + k + 7] * w7;
          s2 += x[x2 + k] * w0 + x[x2 + k + 1] * w1 + x[x2 + k + 2] * w2 + x[x2 + k + 3] * w3
              + x[x2 + k + 4] * w4 + x[x2 + k + 5] * w5 + x[x2 + k + 6] * w6 + x[x2 + k + 7] * w7;
          s3 += x[x3 + k] * w0 + x[x3 + k + 1] * w1 + x[x3 + k + 2] * w2 + x[x3 + k + 3] * w3
              + x[x3 + k + 4] * w4 + x[x3 + k + 5] * w5 + x[x3 + k + 6] * w6 + x[x3 + k + 7] * w7;
        }
        for (; k < In; k++) {
          const wk = q[wOff + k];
          s0 += x[x0 + k] * wk;
          s1 += x[x1 + k] * wk;
          s2 += x[x2 + k] * wk;
          s3 += x[x3 + k] * wk;
        }
        dst[n * Out + m] = s0 * scale + bias;
        dst[(n + 1) * Out + m] = s1 * scale + bias;
        dst[(n + 2) * Out + m] = s2 * scale + bias;
        dst[(n + 3) * Out + m] = s3 * scale + bias;
      }
      for (; n < N; n++) {
        const xOff = n * In;
        let sum = 0.0;
        for (let k = 0; k < In; k++) sum += x[xOff + k] * q[wOff + k];
        dst[n * Out + m] = sum * scale + bias;
      }
    }
  } else {
    const w = wTensor.data;
    const In4 = In & ~3;
    for (let n = 0; n < N; n++) {
      const xOff = n * In;
      const yOff = n * Out;
      for (let m = 0; m < Out; m++) {
        const wOff = m * In;
        let sum = 0.0;
        let k = 0;
        for (; k < In4; k += 4) {
          sum += x[xOff + k] * w[wOff + k]
               + x[xOff + k + 1] * w[wOff + k + 1]
               + x[xOff + k + 2] * w[wOff + k + 2]
               + x[xOff + k + 3] * w[wOff + k + 3];
        }
        for (; k < In; k++) sum += x[xOff + k] * w[wOff + k];
        dst[yOff + m] = sum + (b ? b[m] : 0.0);
      }
    }
  }
  return dst;
}

function runLinearCPU(mdl, x, N, wTensor, bTensor, out) {
  if (mdl && mdl.wasmEngine && wTensor.dtype === "i8_row") {
    const res = mdl.wasmEngine.linear(x, N, wTensor, out);
    if (res) return res;
  }
  return linearCPU(x, N, wTensor, bTensor, out);
}

// ---------------- Full GPU-Resident WebGPU WGSL Transformer Backend ----------------

const WGSL_MATMUL_I8 = `
struct Params {
  N: u32,
  M: u32,
  K4: u32,
  hasBias: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> W: array<u32>;
@group(0) @binding(3) var<storage, read> S: array<f32>;
@group(0) @binding(4) var<storage, read> B: array<f32>;
@group(0) @binding(5) var<storage, read_write> Y: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = gid.x;
  let n0 = gid.y * 4u;
  if (m >= params.M || n0 >= params.N) { return; }
  let n1 = n0 + 1u;
  let n2 = n0 + 2u;
  let n3 = n0 + 3u;
  let has1 = n1 < params.N;
  let has2 = n2 < params.N;
  let has3 = n3 < params.N;

  let wBase = m * params.K4;
  let xBase0 = n0 * params.K4;
  let xBase1 = xBase0 + params.K4;
  let xBase2 = xBase1 + params.K4;
  let xBase3 = xBase2 + params.K4;

  var acc0: f32 = 0.0;
  var acc1: f32 = 0.0;
  var acc2: f32 = 0.0;
  var acc3: f32 = 0.0;

  for (var k: u32 = 0u; k < params.K4; k = k + 1u) {
    let packed = W[wBase + k];
    let wv = vec4<f32>(
      f32((i32(packed) << 24u) >> 24u),
      f32((i32(packed) << 16u) >> 24u),
      f32((i32(packed) << 8u) >> 24u),
      f32(i32(packed) >> 24u)
    );
    acc0 = acc0 + dot(X[xBase0 + k], wv);
    if (has1) { acc1 = acc1 + dot(X[xBase1 + k], wv); }
    if (has2) { acc2 = acc2 + dot(X[xBase2 + k], wv); }
    if (has3) { acc3 = acc3 + dot(X[xBase3 + k], wv); }
  }

  let scale = S[m];
  let bias = select(0.0, B[m], params.hasBias != 0u);
  Y[n0 * params.M + m] = acc0 * scale + bias;
  if (has1) { Y[n1 * params.M + m] = acc1 * scale + bias; }
  if (has2) { Y[n2 * params.M + m] = acc2 * scale + bias; }
  if (has3) { Y[n3 * params.M + m] = acc3 * scale + bias; }
}
`;

const WGSL_MATMUL_F32 = `
struct Params {
  N: u32,
  M: u32,
  K4: u32,
  hasBias: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> W: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = gid.x;
  let n0 = gid.y * 4u;
  if (m >= params.M || n0 >= params.N) { return; }
  let n1 = n0 + 1u;
  let n2 = n0 + 2u;
  let n3 = n0 + 3u;
  let has1 = n1 < params.N;
  let has2 = n2 < params.N;
  let has3 = n3 < params.N;

  let wBase = m * params.K4;
  let xBase0 = n0 * params.K4;
  let xBase1 = xBase0 + params.K4;
  let xBase2 = xBase1 + params.K4;
  let xBase3 = xBase2 + params.K4;

  var acc0: f32 = 0.0;
  var acc1: f32 = 0.0;
  var acc2: f32 = 0.0;
  var acc3: f32 = 0.0;

  for (var k: u32 = 0u; k < params.K4; k = k + 1u) {
    let wv = W[wBase + k];
    acc0 = acc0 + dot(X[xBase0 + k], wv);
    if (has1) { acc1 = acc1 + dot(X[xBase1 + k], wv); }
    if (has2) { acc2 = acc2 + dot(X[xBase2 + k], wv); }
    if (has3) { acc3 = acc3 + dot(X[xBase3 + k], wv); }
  }

  let bias = select(0.0, B[m], params.hasBias != 0u);
  Y[n0 * params.M + m] = acc0 + bias;
  if (has1) { Y[n1 * params.M + m] = acc1 + bias; }
  if (has2) { Y[n2 * params.M + m] = acc2 + bias; }
  if (has3) { Y[n3 * params.M + m] = acc3 + bias; }
}
`;

const WGSL_LN_MODULATE = `
struct Params {
  N: u32,
  D: u32,
  xTokenOffset: u32,
  shiftOff: u32,
  scaleOff: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> ADA: array<f32>;
@group(0) @binding(3) var<storage, read_write> OUT: array<f32>;

var<workgroup> sh: array<f32, 64>;

fn safe_tanh2(v: f32) -> f32 {
  return 2.0 * tanh(clamp(0.5 * v, -15.0, 15.0));
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let t = wid.x;
  let tid = lid.x;
  let D = params.D;
  let xBase = (t + params.xTokenOffset) * D;
  let outBase = t * D;

  var sum: f32 = 0.0;
  for (var d: u32 = tid; d < D; d = d + 64u) {
    sum = sum + X[xBase + d];
  }
  sh[tid] = sum;
  workgroupBarrier();
  if (tid < 32u) { sh[tid] = sh[tid] + sh[tid + 32u]; }
  workgroupBarrier();
  if (tid < 16u) { sh[tid] = sh[tid] + sh[tid + 16u]; }
  workgroupBarrier();
  if (tid < 8u) { sh[tid] = sh[tid] + sh[tid + 8u]; }
  workgroupBarrier();
  if (tid < 4u) { sh[tid] = sh[tid] + sh[tid + 4u]; }
  workgroupBarrier();
  if (tid < 2u) { sh[tid] = sh[tid] + sh[tid + 2u]; }
  workgroupBarrier();
  if (tid == 0u) { sh[0] = sh[0] + sh[1]; }
  workgroupBarrier();
  let mean = sh[0] / f32(D);
  workgroupBarrier();

  var vsum: f32 = 0.0;
  for (var d: u32 = tid; d < D; d = d + 64u) {
    let diff = X[xBase + d] - mean;
    vsum = vsum + diff * diff;
  }
  sh[tid] = vsum;
  workgroupBarrier();
  if (tid < 32u) { sh[tid] = sh[tid] + sh[tid + 32u]; }
  workgroupBarrier();
  if (tid < 16u) { sh[tid] = sh[tid] + sh[tid + 16u]; }
  workgroupBarrier();
  if (tid < 8u) { sh[tid] = sh[tid] + sh[tid + 8u]; }
  workgroupBarrier();
  if (tid < 4u) { sh[tid] = sh[tid] + sh[tid + 4u]; }
  workgroupBarrier();
  if (tid < 2u) { sh[tid] = sh[tid] + sh[tid + 2u]; }
  workgroupBarrier();
  if (tid == 0u) { sh[0] = sh[0] + sh[1]; }
  workgroupBarrier();
  let inv = inverseSqrt(sh[0] / f32(D) + 1e-6);

  for (var d: u32 = tid; d < D; d = d + 64u) {
    let sc = safe_tanh2(ADA[params.scaleOff + d]);
    let sf = ADA[params.shiftOff + d];
    OUT[outBase + d] = (X[xBase + d] - mean) * inv * (1.0 + sc) + sf;
  }
}
`;

const WGSL_QK_RMSNORM_ROPE = `
struct Params {
  N: u32,
  D: u32,
  H: u32,
  hd: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> QKV: array<f32>;
@group(0) @binding(2) var<storage, read> QN: array<f32>;
@group(0) @binding(3) var<storage, read> KN: array<f32>;
@group(0) @binding(4) var<storage, read> COS: array<f32>;
@group(0) @binding(5) var<storage, read> SIN: array<f32>;
@group(0) @binding(6) var<storage, read_write> Q: array<f32>;
@group(0) @binding(7) var<storage, read_write> K: array<f32>;
@group(0) @binding(8) var<storage, read_write> V: array<f32>;

var<workgroup> shQ: array<f32, 32>;
var<workgroup> shK: array<f32, 32>;

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let t = wid.x;
  let h = wid.y;
  let p = lid.x;

  let d0 = p * 2u;
  let d1 = d0 + 1u;
  let base = t * 3u * params.D;
  let qSrc = base + h * 64u;
  let kSrc = base + params.D + h * 64u;
  let vSrc = base + 2u * params.D + h * 64u;
  let dstOff = (h * params.N + t) * 64u;

  let q0 = QKV[qSrc + d0];
  let q1 = QKV[qSrc + d1];
  let k0 = QKV[kSrc + d0];
  let k1 = QKV[kSrc + d1];
  V[dstOff + d0] = QKV[vSrc + d0];
  V[dstOff + d1] = QKV[vSrc + d1];

  shQ[p] = q0 * q0 + q1 * q1;
  shK[p] = k0 * k0 + k1 * k1;
  workgroupBarrier();
  if (p < 16u) { shQ[p] = shQ[p] + shQ[p + 16u]; shK[p] = shK[p] + shK[p + 16u]; }
  workgroupBarrier();
  if (p < 8u) { shQ[p] = shQ[p] + shQ[p + 8u]; shK[p] = shK[p] + shK[p + 8u]; }
  workgroupBarrier();
  if (p < 4u) { shQ[p] = shQ[p] + shQ[p + 4u]; shK[p] = shK[p] + shK[p + 4u]; }
  workgroupBarrier();
  if (p < 2u) { shQ[p] = shQ[p] + shQ[p + 2u]; shK[p] = shK[p] + shK[p + 2u]; }
  workgroupBarrier();
  if (p == 0u) { shQ[0] = shQ[0] + shQ[1]; shK[0] = shK[0] + shK[1]; }
  workgroupBarrier();

  let qInv = inverseSqrt(shQ[0] / 64.0 + 1e-6);
  let kInv = inverseSqrt(shK[0] / 64.0 + 1e-6);
  let cVal = COS[t * 32u + p];
  let sVal = SIN[t * 32u + p];

  let qn0 = q0 * qInv * QN[d0];
  let qn1 = q1 * qInv * QN[d1];
  Q[dstOff + d0] = qn0 * cVal - qn1 * sVal;
  Q[dstOff + d1] = qn0 * sVal + qn1 * cVal;

  let kn0 = k0 * kInv * KN[d0];
  let kn1 = k1 * kInv * KN[d1];
  K[dstOff + d0] = kn0 * cVal - kn1 * sVal;
  K[dstOff + d1] = kn0 * sVal + kn1 * cVal;
}
`;

const WGSL_SDPA_ATTN = `
struct Params {
  N: u32,
  D: u32,
  invSqrtHd: f32,
  _pad: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read> K: array<f32>;
@group(0) @binding(3) var<storage, read> V: array<f32>;
@group(0) @binding(4) var<storage, read_write> ATTN: array<f32>;

var<workgroup> shDot: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let i = wid.x;
  let h = wid.y;
  let d = lid.x;
  let N = params.N;

  let hBase = h * N * 64u;
  let qVal = Q[hBase + i * 64u + d];

  var m_prev: f32 = -1e30;
  var l_prev: f32 = 0.0;
  var acc: f32 = 0.0;

  for (var j: u32 = 0u; j < N; j = j + 1u) {
    let kj = hBase + j * 64u;
    shDot[d] = qVal * K[kj + d];
    workgroupBarrier();
    if (d < 32u) { shDot[d] = shDot[d] + shDot[d + 32u]; }
    workgroupBarrier();
    if (d < 16u) { shDot[d] = shDot[d] + shDot[d + 16u]; }
    workgroupBarrier();
    if (d < 8u) { shDot[d] = shDot[d] + shDot[d + 8u]; }
    workgroupBarrier();
    if (d < 4u) { shDot[d] = shDot[d] + shDot[d + 4u]; }
    workgroupBarrier();
    if (d < 2u) { shDot[d] = shDot[d] + shDot[d + 2u]; }
    workgroupBarrier();
    if (d == 0u) { shDot[0] = shDot[0] + shDot[1]; }
    workgroupBarrier();

    let s = shDot[0] * params.invSqrtHd;
    let m_new = max(m_prev, s);
    let alpha = exp(m_prev - m_new);
    let p_j = exp(s - m_new);
    l_prev = l_prev * alpha + p_j;
    acc = acc * alpha + p_j * V[kj + d];
    m_prev = m_new;
    workgroupBarrier();
  }

  ATTN[i * params.D + h * 64u + d] = acc / l_prev;
}
`;

const WGSL_SWIGLU = `
struct Params {
  N: u32,
  mlpH: u32,
  _p0: u32,
  _p1: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> W12: array<f32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let total = params.N * params.mlpH;
  if (idx >= total) { return; }
  let t = idx / params.mlpH;
  let k = idx - t * params.mlpH;
  let src = t * 2u * params.mlpH;
  let u = W12[src + k];
  let v = W12[src + params.mlpH + k];
  let neg = clamp(-u, -80.0, 80.0);
  OUT[idx] = (u / (1.0 + exp(neg))) * v;
}
`;

const WGSL_RMSNORM_GATE_ADD = `
struct Params {
  N: u32,
  D: u32,
  gateOff: u32,
  _pad: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> Y: array<f32>;
@group(0) @binding(2) var<storage, read> PNW: array<f32>;
@group(0) @binding(3) var<storage, read> ADA: array<f32>;
@group(0) @binding(4) var<storage, read_write> X: array<f32>;

var<workgroup> sh: array<f32, 64>;

fn safe_tanh2(v: f32) -> f32 {
  return 2.0 * tanh(clamp(0.5 * v, -15.0, 15.0));
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let t = wid.x;
  let tid = lid.x;
  let D = params.D;
  let base = t * D;

  var sq: f32 = 0.0;
  for (var d: u32 = tid; d < D; d = d + 64u) {
    let v = Y[base + d];
    sq = sq + v * v;
  }
  sh[tid] = sq;
  workgroupBarrier();
  if (tid < 32u) { sh[tid] = sh[tid] + sh[tid + 32u]; }
  workgroupBarrier();
  if (tid < 16u) { sh[tid] = sh[tid] + sh[tid + 16u]; }
  workgroupBarrier();
  if (tid < 8u) { sh[tid] = sh[tid] + sh[tid + 8u]; }
  workgroupBarrier();
  if (tid < 4u) { sh[tid] = sh[tid] + sh[tid + 4u]; }
  workgroupBarrier();
  if (tid < 2u) { sh[tid] = sh[tid] + sh[tid + 2u]; }
  workgroupBarrier();
  if (tid == 0u) { sh[0] = sh[0] + sh[1]; }
  workgroupBarrier();

  let inv = inverseSqrt(sh[0] / f32(D) + 1e-6);
  for (var d: u32 = tid; d < D; d = d + 64u) {
    let g = safe_tanh2(ADA[params.gateOff + d]);
    X[base + d] = X[base + d] + g * (Y[base + d] * inv * PNW[d]);
  }
}
`;

class WebGPUBackend {
  constructor(device, pipelines) {
    this.device = device;
    this.pipes = pipelines;
    this.modelCache = new WeakMap();
    this.zeroBias = this._makeBuf(new Float32Array(4), GPUBufferUsage.STORAGE);
  }

  static async tryCreate() {
    if (typeof navigator === "undefined" || !navigator.gpu) return null;
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      if (!adapter) return null;
      const maxBuf = Math.min(adapter.limits.maxStorageBufferBindingSize || 134217728, 268435456);
      const device = await adapter.requestDevice({
        requiredLimits: maxBuf > 134217728 ? { maxStorageBufferBindingSize: maxBuf } : {},
      });
      const mk = async (code) => device.createComputePipelineAsync({
        layout: "auto",
        compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
      });
      const [matmulI8, matmulF32, lnMod, qkRope, sdpa, swiglu, rmsGateAdd] = await Promise.all([
        mk(WGSL_MATMUL_I8),
        mk(WGSL_MATMUL_F32),
        mk(WGSL_LN_MODULATE),
        mk(WGSL_QK_RMSNORM_ROPE),
        mk(WGSL_SDPA_ATTN),
        mk(WGSL_SWIGLU),
        mk(WGSL_RMSNORM_GATE_ADD),
      ]);
      return new WebGPUBackend(device, { matmulI8, matmulF32, lnMod, qkRope, sdpa, swiglu, rmsGateAdd });
    } catch (err) {
      if (typeof console !== "undefined" && console.warn) console.warn("[GiR WebGPU init fallback]", err);
      return null;
    }
  }

  _makeBuf(typedArr, usage) {
    const byteLen = Math.max(16, (typedArr.byteLength + 3) & ~3);
    const buf = this.device.createBuffer({ size: byteLen, usage, mappedAtCreation: true });
    new Uint8Array(buf.getMappedRange()).set(
      new Uint8Array(typedArr.buffer, typedArr.byteOffset, typedArr.byteLength)
    );
    buf.unmap();
    return buf;
  }

  _makeUniformU32(arr) {
    const u32 = new Uint32Array(arr);
    return this._makeBuf(u32, GPUBufferUsage.UNIFORM);
  }

  _makeLinearOp(wTensor, bTensor, N, xBuf, yBuf) {
    const M = wTensor.shape[0];
    const K = wTensor.shape[1];
    const K4 = K >>> 2;
    const hasBias = bTensor ? 1 : 0;
    const pBuf = this._makeUniformU32([N, M, K4, hasBias]);
    const bBuf = bTensor ? this._makeBuf(bTensor.data, GPUBufferUsage.STORAGE) : this.zeroBias;
    const wgX = Math.ceil(M / 64);
    const wgY = Math.ceil(N / 4);

    if (wTensor.dtype === "i8_row") {
      const wBuf = this._makeBuf(wTensor.u32, GPUBufferUsage.STORAGE);
      const sBuf = this._makeBuf(wTensor.scale, GPUBufferUsage.STORAGE);
      const bg = this.device.createBindGroup({
        layout: this.pipes.matmulI8.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: pBuf } },
          { binding: 1, resource: { buffer: xBuf } },
          { binding: 2, resource: { buffer: wBuf } },
          { binding: 3, resource: { buffer: sBuf } },
          { binding: 4, resource: { buffer: bBuf } },
          { binding: 5, resource: { buffer: yBuf } },
        ],
      });
      return { pipe: this.pipes.matmulI8, bg, wgX, wgY };
    }

    const wBuf = this._makeBuf(wTensor.data, GPUBufferUsage.STORAGE);
    const bg = this.device.createBindGroup({
      layout: this.pipes.matmulF32.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: pBuf } },
        { binding: 1, resource: { buffer: xBuf } },
        { binding: 2, resource: { buffer: wBuf } },
        { binding: 3, resource: { buffer: bBuf } },
        { binding: 4, resource: { buffer: yBuf } },
      ],
    });
    return { pipe: this.pipes.matmulF32, bg, wgX, wgY };
  }

  prepareTransformerModel(mdl) {
    let plan = this.modelCache.get(mdl);
    if (plan) return plan;

    const M = mdl.meta;
    const T = mdl.tensors;
    const isPrior = M.kind === "StatePrior";
    const N = isPrior ? M.n_tokens : M.n_total;
    const D = M.dim;
    const H = M.num_heads;
    const hd = M.head_dim;
    const mlpH = M.mlp_hidden;
    if (hd !== 64 || (D % 64) !== 0) {
      throw new Error(`Unsupported WebGPU geometry D=${D}, hd=${hd}`);
    }

    const nOut = isPrior ? M.n_tokens : M.n_patches;
    const outDim = isPrior ? M.state_dim : M.patch_size * M.patch_size * 3;
    const xTokenOffset = isPrior ? 0 : M.n_prefix;
    const outBytes = nOut * outDim * 4;

    const mkStor = (bytes, extra = 0) => this.device.createBuffer({
      size: Math.max(16, (bytes + 3) & ~3),
      usage: GPUBufferUsage.STORAGE | extra,
    });

    const xBuf = mkStor(N * D * 4, GPUBufferUsage.COPY_DST);
    const cSiluBuf = mkStor(D * 4, GPUBufferUsage.COPY_DST);
    const adaBuf = mkStor(6 * D * 4);
    const hBuf = mkStor(Math.max(N, nOut) * D * 4);
    const qkvBuf = mkStor(N * 3 * D * 4);
    const qBuf = mkStor(H * N * hd * 4);
    const kBuf = mkStor(H * N * hd * 4);
    const vBuf = mkStor(H * N * hd * 4);
    const attnBuf = mkStor(N * D * 4);
    const projBuf = mkStor(N * D * 4);
    const w12Buf = mkStor(N * 2 * mlpH * 4);
    const swigluBuf = mkStor(N * mlpH * 4);
    const fAdaBuf = mkStor(2 * D * 4);
    const outBuf = mkStor(outBytes, GPUBufferUsage.COPY_SRC);
    const readBuf = this.device.createBuffer({
      size: Math.max(16, outBytes),
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    const cosBuf = this._makeBuf(T["__rope_cos"].data, GPUBufferUsage.STORAGE);
    const sinBuf = this._makeBuf(T["__rope_sin"].data, GPUBufferUsage.STORAGE);

    const ln1Uniform = this._makeUniformU32([N, D, 0, 0, D, 0, 0, 0]);
    const ln2Uniform = this._makeUniformU32([N, D, 0, 3 * D, 4 * D, 0, 0, 0]);
    const ropeUniform = this._makeUniformU32([N, D, H, hd]);
    const sdpaU32 = new ArrayBuffer(16);
    new Uint32Array(sdpaU32, 0, 2).set([N, D]);
    new Float32Array(sdpaU32, 8, 1).set([1.0 / Math.sqrt(hd)]);
    const sdpaUniform = this._makeBuf(new Uint8Array(sdpaU32), GPUBufferUsage.UNIFORM);
    const swigluUniform = this._makeUniformU32([N, mlpH, 0, 0]);
    const rg1Uniform = this._makeUniformU32([N, D, 2 * D, 0]);
    const rg2Uniform = this._makeUniformU32([N, D, 5 * D, 0]);

    const ln1BG = this.device.createBindGroup({
      layout: this.pipes.lnMod.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: ln1Uniform } },
        { binding: 1, resource: { buffer: xBuf } },
        { binding: 2, resource: { buffer: adaBuf } },
        { binding: 3, resource: { buffer: hBuf } },
      ],
    });
    const ln2BG = this.device.createBindGroup({
      layout: this.pipes.lnMod.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: ln2Uniform } },
        { binding: 1, resource: { buffer: xBuf } },
        { binding: 2, resource: { buffer: adaBuf } },
        { binding: 3, resource: { buffer: hBuf } },
      ],
    });
    const sdpaBG = this.device.createBindGroup({
      layout: this.pipes.sdpa.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: sdpaUniform } },
        { binding: 1, resource: { buffer: qBuf } },
        { binding: 2, resource: { buffer: kBuf } },
        { binding: 3, resource: { buffer: vBuf } },
        { binding: 4, resource: { buffer: attnBuf } },
      ],
    });
    const swigluBG = this.device.createBindGroup({
      layout: this.pipes.swiglu.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: swigluUniform } },
        { binding: 1, resource: { buffer: w12Buf } },
        { binding: 2, resource: { buffer: swigluBuf } },
      ],
    });

    const blocks = [];
    for (let b = 0; b < M.depth; b++) {
      const pfx = `blocks.${b}.`;
      const qnBuf = this._makeBuf(T[pfx + "q_norm.weight"].data, GPUBufferUsage.STORAGE);
      const knBuf = this._makeBuf(T[pfx + "k_norm.weight"].data, GPUBufferUsage.STORAGE);
      const pn1Buf = this._makeBuf(T[pfx + "post_norm1.weight"].data, GPUBufferUsage.STORAGE);
      const pn2Buf = this._makeBuf(T[pfx + "post_norm2.weight"].data, GPUBufferUsage.STORAGE);

      const ropeBG = this.device.createBindGroup({
        layout: this.pipes.qkRope.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: ropeUniform } },
          { binding: 1, resource: { buffer: qkvBuf } },
          { binding: 2, resource: { buffer: qnBuf } },
          { binding: 3, resource: { buffer: knBuf } },
          { binding: 4, resource: { buffer: cosBuf } },
          { binding: 5, resource: { buffer: sinBuf } },
          { binding: 6, resource: { buffer: qBuf } },
          { binding: 7, resource: { buffer: kBuf } },
          { binding: 8, resource: { buffer: vBuf } },
        ],
      });
      const rg1BG = this.device.createBindGroup({
        layout: this.pipes.rmsGateAdd.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: rg1Uniform } },
          { binding: 1, resource: { buffer: projBuf } },
          { binding: 2, resource: { buffer: pn1Buf } },
          { binding: 3, resource: { buffer: adaBuf } },
          { binding: 4, resource: { buffer: xBuf } },
        ],
      });
      const rg2BG = this.device.createBindGroup({
        layout: this.pipes.rmsGateAdd.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: rg2Uniform } },
          { binding: 1, resource: { buffer: projBuf } },
          { binding: 2, resource: { buffer: pn2Buf } },
          { binding: 3, resource: { buffer: adaBuf } },
          { binding: 4, resource: { buffer: xBuf } },
        ],
      });

      blocks.push({
        adaOp: this._makeLinearOp(T[pfx + "adaLN.1.weight"], T[pfx + "adaLN.1.bias"], 1, cSiluBuf, adaBuf),
        qkvOp: this._makeLinearOp(T[pfx + "qkv.weight"], T[pfx + "qkv.bias"], N, hBuf, qkvBuf),
        ropeBG,
        projOp: this._makeLinearOp(T[pfx + "proj.weight"], T[pfx + "proj.bias"], N, attnBuf, projBuf),
        rg1BG,
        w12Op: this._makeLinearOp(T[pfx + "mlp.w12.weight"], T[pfx + "mlp.w12.bias"], N, hBuf, w12Buf),
        w3Op: this._makeLinearOp(T[pfx + "mlp.w3.weight"], T[pfx + "mlp.w3.bias"], N, swigluBuf, projBuf),
        rg2BG,
      });
    }

    const finalAdaOp = this._makeLinearOp(T["final_adaLN.1.weight"], T["final_adaLN.1.bias"], 1, cSiluBuf, fAdaBuf);
    const finalLNUniform = this._makeUniformU32([nOut, D, xTokenOffset, 0, D, 0, 0, 0]);
    const finalLNBG = this.device.createBindGroup({
      layout: this.pipes.lnMod.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: finalLNUniform } },
        { binding: 1, resource: { buffer: xBuf } },
        { binding: 2, resource: { buffer: fAdaBuf } },
        { binding: 3, resource: { buffer: hBuf } },
      ],
    });
    const outWKey = isPrior ? "out_proj.weight" : "final_linear.weight";
    const outBKey = isPrior ? "out_proj.bias" : "final_linear.bias";
    const finalLinearOp = this._makeLinearOp(T[outWKey], T[outBKey], nOut, hBuf, outBuf);

    plan = {
      N, H, mlpH, nOut, outDim, outBytes,
      xBuf, cSiluBuf, outBuf, readBuf,
      ln1BG, ln2BG, sdpaBG, swigluBG,
      blocks, finalAdaOp, finalLNBG, finalLinearOp,
    };
    this.modelCache.set(mdl, plan);
    return plan;
  }

  async runTransformer(mdl, x0, cSilu) {
    const plan = this.prepareTransformerModel(mdl);
    this.device.queue.writeBuffer(plan.xBuf, 0, x0.buffer, x0.byteOffset, x0.byteLength);
    this.device.queue.writeBuffer(plan.cSiluBuf, 0, cSilu.buffer, cSilu.byteOffset, cSilu.byteLength);

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    const { N, H, mlpH } = plan;
    const swigluGroups = Math.ceil((N * mlpH) / 256);

    const dispatchLin = (op) => {
      pass.setPipeline(op.pipe);
      pass.setBindGroup(0, op.bg);
      pass.dispatchWorkgroups(op.wgX, op.wgY, 1);
    };

    for (let b = 0; b < plan.blocks.length; b++) {
      const blk = plan.blocks[b];
      dispatchLin(blk.adaOp);

      pass.setPipeline(this.pipes.lnMod);
      pass.setBindGroup(0, plan.ln1BG);
      pass.dispatchWorkgroups(N, 1, 1);

      dispatchLin(blk.qkvOp);

      pass.setPipeline(this.pipes.qkRope);
      pass.setBindGroup(0, blk.ropeBG);
      pass.dispatchWorkgroups(N, H, 1);

      pass.setPipeline(this.pipes.sdpa);
      pass.setBindGroup(0, plan.sdpaBG);
      pass.dispatchWorkgroups(N, H, 1);

      dispatchLin(blk.projOp);

      pass.setPipeline(this.pipes.rmsGateAdd);
      pass.setBindGroup(0, blk.rg1BG);
      pass.dispatchWorkgroups(N, 1, 1);

      pass.setPipeline(this.pipes.lnMod);
      pass.setBindGroup(0, plan.ln2BG);
      pass.dispatchWorkgroups(N, 1, 1);

      dispatchLin(blk.w12Op);

      pass.setPipeline(this.pipes.swiglu);
      pass.setBindGroup(0, plan.swigluBG);
      pass.dispatchWorkgroups(swigluGroups, 1, 1);

      dispatchLin(blk.w3Op);

      pass.setPipeline(this.pipes.rmsGateAdd);
      pass.setBindGroup(0, blk.rg2BG);
      pass.dispatchWorkgroups(N, 1, 1);
    }

    dispatchLin(plan.finalAdaOp);

    pass.setPipeline(this.pipes.lnMod);
    pass.setBindGroup(0, plan.finalLNBG);
    pass.dispatchWorkgroups(plan.nOut, 1, 1);

    dispatchLin(plan.finalLinearOp);
    pass.end();

    enc.copyBufferToBuffer(plan.outBuf, 0, plan.readBuf, 0, plan.outBytes);
    this.device.queue.submit([enc.finish()]);

    await plan.readBuf.mapAsync(GPUMapMode.READ, 0, plan.outBytes);
    const out = new Float32Array(plan.readBuf.getMappedRange(0, plan.outBytes).slice(0));
    plan.readBuf.unmap();
    return out;
  }
}

// ---------------- CPU SandwichDiTBlock Forward ----------------

function runSandwichBlockCPU(mdl, T, pfx, x, N, D, H, hd, mlpH, c, cos, sin) {
  const cSilu = siluCopy(c);
  const ada = runLinearCPU(mdl, cSilu, 1, T[pfx + "adaLN.1.weight"], T[pfx + "adaLN.1.bias"]);
  const s1 = ada.subarray(0, D);
  const sc1 = new Float32Array(D);
  const g1 = new Float32Array(D);
  const s2 = ada.subarray(3 * D, 4 * D);
  const sc2 = new Float32Array(D);
  const g2 = new Float32Array(D);
  for (let d = 0; d < D; d++) {
    sc1[d] = boundedTanh2(ada[D + d]);
    g1[d] = boundedTanh2(ada[2 * D + d]);
    sc2[d] = boundedTanh2(ada[4 * D + d]);
    g2[d] = boundedTanh2(ada[5 * D + d]);
  }

  const h1 = modulate(layerNorm(x, N, D, null, null), N, D, s1, sc1);
  const qkv = runLinearCPU(mdl, h1, N, T[pfx + "qkv.weight"], T[pfx + "qkv.bias"]);

  const Q = new Float32Array(H * N * hd);
  const K = new Float32Array(H * N * hd);
  const V = new Float32Array(H * N * hd);
  const qW = T[pfx + "q_norm.weight"].data;
  const kW = T[pfx + "k_norm.weight"].data;
  const half = hd >>> 1;

  for (let t = 0; t < N; t++) {
    const base = t * 3 * D;
    const rBase = t * half;
    for (let h = 0; h < H; h++) {
      const qSrc = base + h * hd;
      const kSrc = base + D + h * hd;
      const vSrc = base + 2 * D + h * hd;
      const dstOff = (h * N + t) * hd;

      let qSq = 0.0, kSq = 0.0;
      for (let d = 0; d < hd; d++) {
        const qv = qkv[qSrc + d], kv = qkv[kSrc + d];
        qSq += qv * qv;
        kSq += kv * kv;
        V[dstOff + d] = qkv[vSrc + d];
      }
      const qInv = 1.0 / Math.sqrt(qSq / hd + 1e-6);
      const kInv = 1.0 / Math.sqrt(kSq / hd + 1e-6);

      for (let p = 0; p < half; p++) {
        const cVal = cos[rBase + p];
        const sVal = sin[rBase + p];
        const d0 = p << 1, d1 = d0 + 1;

        const q0 = qkv[qSrc + d0] * qInv * qW[d0];
        const q1 = qkv[qSrc + d1] * qInv * qW[d1];
        Q[dstOff + d0] = q0 * cVal - q1 * sVal;
        Q[dstOff + d1] = q0 * sVal + q1 * cVal;

        const k0 = qkv[kSrc + d0] * kInv * kW[d0];
        const k1 = qkv[kSrc + d1] * kInv * kW[d1];
        K[dstOff + d0] = k0 * cVal - k1 * sVal;
        K[dstOff + d1] = k0 * sVal + k1 * cVal;
      }
    }
  }

  const attnCat = new Float32Array(N * D);
  const scale = 1.0 / Math.sqrt(hd);
  const scores = new Float32Array(N);
  for (let h = 0; h < H; h++) {
    const hBase = h * N * hd;
    for (let i = 0; i < N; i++) {
      const qi = hBase + i * hd;
      let maxS = -1e30;
      for (let j = 0; j < N; j++) {
        const kj = hBase + j * hd;
        let dot = 0.0;
        for (let d = 0; d < hd; d += 4) {
          dot += Q[qi + d] * K[kj + d]
               + Q[qi + d + 1] * K[kj + d + 1]
               + Q[qi + d + 2] * K[kj + d + 2]
               + Q[qi + d + 3] * K[kj + d + 3];
        }
        const s = dot * scale;
        scores[j] = s;
        if (s > maxS) maxS = s;
      }
      let sumExp = 0.0;
      for (let j = 0; j < N; j++) {
        const e = Math.exp(scores[j] - maxS);
        scores[j] = e;
        sumExp += e;
      }
      const invSum = 1.0 / sumExp;
      const outBase = i * D + h * hd;
      for (let j = 0; j < N; j++) {
        const p = scores[j] * invSum;
        const vj = hBase + j * hd;
        for (let d = 0; d < hd; d += 4) {
          attnCat[outBase + d] += p * V[vj + d];
          attnCat[outBase + d + 1] += p * V[vj + d + 1];
          attnCat[outBase + d + 2] += p * V[vj + d + 2];
          attnCat[outBase + d + 3] += p * V[vj + d + 3];
        }
      }
    }
  }

  const projOut = runLinearCPU(mdl, attnCat, N, T[pfx + "proj.weight"], T[pfx + "proj.bias"]);
  const pn1 = rmsNormRows(projOut, N, D, T[pfx + "post_norm1.weight"].data);
  for (let t = 0; t < N; t++) {
    const off = t * D;
    for (let d = 0; d < D; d++) x[off + d] += g1[d] * pn1[off + d];
  }

  const h2 = modulate(layerNorm(x, N, D, null, null), N, D, s2, sc2);
  const w12 = runLinearCPU(mdl, h2, N, T[pfx + "mlp.w12.weight"], T[pfx + "mlp.w12.bias"]);
  const swiglu = new Float32Array(N * mlpH);
  for (let t = 0; t < N; t++) {
    const srcOff = t * 2 * mlpH;
    const dstOff = t * mlpH;
    for (let k = 0; k < mlpH; k++) {
      swiglu[dstOff + k] = safeSilu(w12[srcOff + k]) * w12[srcOff + mlpH + k];
    }
  }
  const w3 = runLinearCPU(mdl, swiglu, N, T[pfx + "mlp.w3.weight"], T[pfx + "mlp.w3.bias"]);
  const pn2 = rmsNormRows(w3, N, D, T[pfx + "post_norm2.weight"].data);
  for (let t = 0; t < N; t++) {
    const off = t * D;
    for (let d = 0; d < D; d++) x[off + d] += g2[d] * pn2[off + d];
  }
  return x;
}

// ---------------- Model Forward Passes ----------------

function buildPriorInputs(priorModel, zt, tVal, yClass) {
  const M = priorModel.meta;
  const T = priorModel.tensors;
  const N = M.n_tokens;
  const D = M.dim;

  const x = runLinearCPU(priorModel, zt, N, T["in_proj.weight"], T["in_proj.bias"]);
  if (M.use_pos_emb) {
    const pe = T["pos_emb"].data;
    for (let i = 0; i < x.length; i++) x[i] += pe[i];
  } else {
    const re = T["role_emb"].data;
    for (let d = 0; d < D; d++) x[d] += re[d];
    for (let t = 1; t < N; t++) {
      const off = t * D;
      for (let d = 0; d < D; d++) x[off + d] += re[D + d];
    }
  }

  const freqs = T["__t_freqs"].data;
  const half = freqs.length;
  const tEmb = new Float32Array(D);
  for (let i = 0; i < half; i++) {
    const ang = tVal * freqs[i];
    tEmb[i] = Math.cos(ang);
    tEmb[half + i] = Math.sin(ang);
  }
  const t0 = siluInPlace(runLinearCPU(priorModel, tEmb, 1, T["t_mlp.0.weight"], T["t_mlp.0.bias"]));
  const c = runLinearCPU(priorModel, t0, 1, T["t_mlp.2.weight"], T["t_mlp.2.bias"]);
  const yTen = T["y_emb.weight"];
  const yOff = yClass * D;
  if (yTen.dtype === "i8_row") {
    const ySc = yTen.scale[yClass];
    for (let d = 0; d < D; d++) c[d] += yTen.q[yOff + d] * ySc;
  } else {
    for (let d = 0; d < D; d++) c[d] += yTen.data[yOff + d];
  }
  return { x, c };
}

export async function priorForwardVel(priorModel, gpu, zt, tVal, yClass) {
  const M = priorModel.meta;
  const T = priorModel.tensors;
  const N = M.n_tokens;
  const D = M.dim;
  const Ds = M.state_dim;

  const { x, c } = buildPriorInputs(priorModel, zt, tVal, yClass);
  let rawOut;
  if (gpu) {
    rawOut = await gpu.runTransformer(priorModel, x, siluCopy(c));
  } else {
    const cos = T["__rope_cos"].data;
    const sin = T["__rope_sin"].data;
    for (let b = 0; b < M.depth; b++) {
      runSandwichBlockCPU(priorModel, T, `blocks.${b}.`, x, N, D, M.num_heads, M.head_dim, M.mlp_hidden, c, cos, sin);
    }
    const fAda = runLinearCPU(priorModel, siluCopy(c), 1, T["final_adaLN.1.weight"], T["final_adaLN.1.bias"]);
    const fShift = fAda.subarray(0, D);
    const fScale = new Float32Array(D);
    for (let d = 0; d < D; d++) fScale[d] = boundedTanh2(fAda[D + d]);
    const xMod = modulate(layerNorm(x, N, D, null, null), N, D, fShift, fScale);
    rawOut = runLinearCPU(priorModel, xMod, N, T["out_proj.weight"], T["out_proj.bias"]);
  }

  if (M.pred_mode === "v") return rawOut;
  const invDenom = 1.0 / Math.max(1.0 - tVal, 0.05);
  const vel = new Float32Array(N * Ds);
  for (let i = 0; i < vel.length; i++) vel[i] = (rawOut[i] - zt[i]) * invDenom;
  return vel;
}

export async function sampleStateEuler(priorModel, gpu, yClass, z0, steps = 16, cfg = 3.5, cfgLo = 0.15, cfgHi = 0.85, onStep = null) {
  const M = priorModel.meta;
  const N = M.n_tokens;
  const D = M.state_dim;
  const z = new Float32Array(z0);
  const shift = M.time_shift;
  const nullY = M.num_classes;

  const tGrid = new Float32Array(steps + 1);
  for (let i = 0; i <= steps; i++) {
    const u = i / steps;
    tGrid[i] = u / (u + shift * (1.0 - u));
  }

  for (let i = 0; i < steps; i++) {
    const t0 = tGrid[i];
    const dt = tGrid[i + 1] - t0;
    if (onStep) onStep(i + 1, steps);
    const vc = await priorForwardVel(priorModel, gpu, z, t0, yClass);
    if (cfg > 1.0 && t0 >= cfgLo && t0 <= cfgHi) {
      const vu = await priorForwardVel(priorModel, gpu, z, t0, nullY);
      for (let k = 0; k < z.length; k++) z[k] += dt * (vu[k] + cfg * (vc[k] - vu[k]));
    } else {
      for (let k = 0; k < z.length; k++) z[k] += dt * vc[k];
    }
  }

  for (let t = 0; t < N; t++) {
    const off = t * D;
    let sq = 0.0;
    for (let d = 0; d < D; d++) sq += z[off + d] * z[off + d];
    const inv = 1.0 / Math.sqrt(Math.max(sq, 1e-12));
    for (let d = 0; d < D; d++) z[off + d] *= inv;
  }
  return z;
}

function buildRendererInputs(renModel, sHat, wNoise) {
  const M = renModel.meta;
  const T = renModel.tensors;
  const D = M.dim;
  const Ds = M.state_dim;
  const nPre = M.n_prefix;
  const nPat = M.n_patches;
  const N = M.n_total;

  // PyTorch nn.LayerNorm(state_dim) defaults to eps=1e-5 (unlike block/final norms which use 1e-6)
  const clsNorm = layerNorm(sHat.subarray(0, Ds), 1, Ds, T["cls_mlp.0.weight"].data, T["cls_mlp.0.bias"].data, null, 1e-5);
  const cls1 = siluInPlace(runLinearCPU(renModel, clsNorm, 1, T["cls_mlp.1.weight"], T["cls_mlp.1.bias"]));
  const c = runLinearCPU(renModel, cls1, 1, T["cls_mlp.3.weight"], T["cls_mlp.3.bias"]);

  const sNorm = layerNorm(sHat, nPre, Ds, T["state_tok_proj.0.weight"].data, T["state_tok_proj.0.bias"].data, null, 1e-5);
  const sToks = runLinearCPU(renModel, sNorm, nPre, T["state_tok_proj.1.weight"], T["state_tok_proj.1.bias"]);
  const wToks = runLinearCPU(renModel, wNoise, nPat, T["w_proj.weight"], T["w_proj.bias"]);
  const role = T["role_emb"].data;

  const x = new Float32Array(N * D);
  for (let d = 0; d < D; d++) x[d] = sToks[d] + role[d];
  for (let t = 1; t < nPre; t++) {
    const off = t * D;
    for (let d = 0; d < D; d++) x[off + d] = sToks[off + d] + role[D + d];
  }
  const r2Off = 2 * D;
  for (let t = 0; t < nPat; t++) {
    const srcOff = t * D;
    const dstOff = (nPre + t) * D;
    for (let d = 0; d < D; d++) x[dstOff + d] = wToks[srcOff + d] + role[r2Off + d];
  }
  return { x, c };
}

function unpatchifyRGBA(M, patches) {
  const g = M.grid;
  const p = M.patch_size;
  const W = M.img_size;
  const rgba = new Uint8ClampedArray(W * W * 4);
  for (let gy = 0; gy < g; gy++) {
    for (let gx = 0; gx < g; gx++) {
      const pBase = (gy * g + gx) * (p * p * 3);
      for (let py = 0; py < p; py++) {
        const y = gy * p + py;
        for (let px = 0; px < p; px++) {
          const xCoord = gx * p + px;
          const src = pBase + (py * p + px) * 3;
          const dst = (y * W + xCoord) * 4;
          const r = Math.min(1.0, Math.max(-1.0, patches[src])) * 0.5 + 0.5;
          const gr = Math.min(1.0, Math.max(-1.0, patches[src + 1])) * 0.5 + 0.5;
          const bl = Math.min(1.0, Math.max(-1.0, patches[src + 2])) * 0.5 + 0.5;
          rgba[dst] = Math.round(r * 255);
          rgba[dst + 1] = Math.round(gr * 255);
          rgba[dst + 2] = Math.round(bl * 255);
          rgba[dst + 3] = 255;
        }
      }
    }
  }
  return rgba;
}

export async function renderOnePassRGB(renModel, gpu, sHat, wNoise, onLayer = null) {
  const M = renModel.meta;
  const T = renModel.tensors;
  const D = M.dim;
  const nPre = M.n_prefix;
  const nPat = M.n_patches;
  const N = M.n_total;

  const { x, c } = buildRendererInputs(renModel, sHat, wNoise);
  let patches;
  if (gpu) {
    if (onLayer) onLayer(1, M.depth);
    patches = await gpu.runTransformer(renModel, x, siluCopy(c));
    if (onLayer) onLayer(M.depth, M.depth);
  } else {
    const cos = T["__rope_cos"].data;
    const sin = T["__rope_sin"].data;
    for (let b = 0; b < M.depth; b++) {
      if (onLayer) onLayer(b + 1, M.depth);
      runSandwichBlockCPU(renModel, T, `blocks.${b}.`, x, N, D, M.num_heads, M.head_dim, M.mlp_hidden, c, cos, sin);
    }
    const xPix = x.subarray(nPre * D);
    const fAda = runLinearCPU(renModel, siluCopy(c), 1, T["final_adaLN.1.weight"], T["final_adaLN.1.bias"]);
    const fShift = fAda.subarray(0, D);
    const fScale = new Float32Array(D);
    for (let d = 0; d < D; d++) fScale[d] = boundedTanh2(fAda[D + d]);
    const xMod = modulate(layerNorm(xPix, nPat, D, null, null), nPat, D, fShift, fScale);
    patches = runLinearCPU(renModel, xMod, nPat, T["final_linear.weight"], T["final_linear.bias"]);
  }

  return { rgba: unpatchifyRGBA(M, patches), patches };
}

export function slerpStates(sA, sB, alpha, nTokens = 17, D = 384) {
  const out = new Float32Array(nTokens * D);
  for (let t = 0; t < nTokens; t++) {
    const off = t * D;
    let dot = 0.0;
    for (let d = 0; d < D; d++) dot += sA[off + d] * sB[off + d];
    dot = Math.min(0.99995, Math.max(-0.99995, dot));
    const omega = Math.acos(dot);
    if (omega < 1e-4) {
      for (let d = 0; d < D; d++) out[off + d] = (1.0 - alpha) * sA[off + d] + alpha * sB[off + d];
    } else {
      const invSin = 1.0 / Math.sin(omega);
      const wA = Math.sin((1.0 - alpha) * omega) * invSin;
      const wB = Math.sin(alpha * omega) * invSin;
      for (let d = 0; d < D; d++) out[off + d] = wA * sA[off + d] + wB * sB[off + d];
    }
  }
  return out;
}

export { parseGRQ8, WebGPUBackend, WasmSimdModelEngine, initWasmForModel };

// ---------------- WebWorker Message Handler ----------------
if (typeof self !== "undefined" && typeof self.postMessage === "function" && typeof process === "undefined") {
  let gpu = null;
  let gpuChecked = false;
  let activeTier = null;
  let priorModel = null;
  let renModel = null;
  const tierCache = new Map();

  async function fetchWithProgress(url, fallbackBytes, onBytes, fallbackUrl) {
    let resp;
    try {
      resp = await fetch(url, { mode: "cors", credentials: "omit" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${url}`);
    } catch (primaryErr) {
      if (!fallbackUrl) throw primaryErr;
      if (typeof console !== "undefined" && console.warn) {
        console.warn("[GiR weight fetch fallback]", primaryErr);
      }
      resp = await fetch(fallbackUrl, { mode: "cors", credentials: "omit" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${fallbackUrl}`);
    }
    const contentLen = parseInt(resp.headers.get("Content-Length") || "0", 10);
    const total = contentLen > 0 ? contentLen : fallbackBytes;
    if (!resp.body) {
      const buf = await resp.arrayBuffer();
      if (onBytes) onBytes(buf.byteLength, buf.byteLength);
      return buf;
    }
    const reader = resp.body.getReader();
    const chunks = [];
    let got = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      got += value.byteLength;
      if (onBytes) onBytes(got, total);
    }
    const merged = new Uint8Array(got);
    let pos = 0;
    for (const c of chunks) {
      merged.set(c, pos);
      pos += c.byteLength;
    }
    if (onBytes) onBytes(got, got);
    return merged.buffer;
  }

  function backendLabel(mdl) {
    if (gpu) return "WebGPU (Full-GPU WGSL INT8)";
    if (mdl && mdl.wasmEngine) return "CPU Worker (WASM SIMD128)";
    return "CPU Worker (JS INT8)";
  }

  self.onmessage = async (ev) => {
    const msg = ev.data;
    try {
      if (msg.type === "init") {
        if (!gpuChecked) {
          gpuChecked = true;
          gpu = await WebGPUBackend.tryCreate();
        }
        const tier = msg.tier || "base";
        const cached = tierCache.get(tier);
        if (cached) {
          activeTier = tier;
          priorModel = cached.priorModel;
          renModel = cached.renModel;
          self.postMessage({
            type: "ready",
            reqId: msg.reqId,
            tier,
            backend: backendLabel(renModel),
            stateDim: renModel.meta.state_dim,
            noiseCh: renModel.meta.noise_ch || 4,
          });
          return;
        }

        const expectedBytes = (msg.expectedMB || 273.0) * 1024 * 1024;
        const halfFallback = Math.round(expectedBytes * 0.5);
        let pGot = 0, pTot = halfFallback;
        let rGot = 0, rTot = halfFallback;
        const reportDl = () => {
          const got = pGot + rGot;
          const tot = Math.max(got, pTot + rTot);
          self.postMessage({
            type: "progress",
            phase: "download",
            loadedMB: (got / (1024 * 1024)).toFixed(1),
            totalMB: (tot / (1024 * 1024)).toFixed(1),
            pct: Math.min(99, Math.round((got / tot) * 100)),
          });
        };

        const [pBuf, rBuf] = await Promise.all([
          fetchWithProgress(msg.priorUrl, halfFallback, (g, t) => { pGot = g; pTot = t; reportDl(); }, msg.priorFallbackUrl),
          fetchWithProgress(msg.rendererUrl, halfFallback, (g, t) => { rGot = g; rTot = t; reportDl(); }, msg.rendererFallbackUrl),
        ]);

        const nextPrior = parseGRQ8(pBuf);
        const nextRen = parseGRQ8(rBuf);

        if (gpu) {
          try {
            gpu.prepareTransformerModel(nextPrior);
            gpu.prepareTransformerModel(nextRen);
          } catch (err) {
            if (typeof console !== "undefined" && console.warn) console.warn("[GiR WebGPU prepare fallback]", err);
            gpu = null;
          }
        }
        if (!gpu) {
          initWasmForModel(nextPrior);
          initWasmForModel(nextRen);
        }

        tierCache.set(tier, { priorModel: nextPrior, renModel: nextRen });
        activeTier = tier;
        priorModel = nextPrior;
        renModel = nextRen;

        self.postMessage({
          type: "ready",
          reqId: msg.reqId,
          tier: activeTier,
          backend: backendLabel(renModel),
          stateDim: renModel.meta.state_dim,
          noiseCh: renModel.meta.noise_ch || 4,
        });
      } else if (msg.type === "generate") {
        const tStart = performance.now();
        const z0 = new Float32Array(msg.z0);
        const w = new Float32Array(msg.w);
        const steps = msg.steps || 16;
        const sHat = await sampleStateEuler(
          priorModel, gpu, msg.classId, z0, steps, msg.cfg ?? 3.5, 0.15, 0.85,
          (st, tot) => self.postMessage({ type: "progress", phase: "prior", step: st, total: tot, pct: Math.round((st / (tot + 2)) * 90) })
        );
        const tPrior = performance.now() - tStart;
        const tRen0 = performance.now();
        const { rgba } = await renderOnePassRGB(
          renModel, gpu, sHat, w,
          (ly, tot) => self.postMessage({ type: "progress", phase: "render", step: ly, total: tot, pct: 90 + Math.round((ly / tot) * 9) })
        );
        const tRen = performance.now() - tRen0;
        self.postMessage(
          { type: "result", reqId: msg.reqId, mode: "generate", sHat, rgba, priorMs: Math.round(tPrior), renMs: Math.round(tRen) },
          [rgba.buffer]
        );
      } else if (msg.type === "render_only") {
        const tRen0 = performance.now();
        const sHat = new Float32Array(msg.sHat);
        const w = new Float32Array(msg.w);
        const { rgba } = await renderOnePassRGB(
          renModel, gpu, sHat, w,
          (ly, tot) => self.postMessage({ type: "progress", phase: "render", step: ly, total: tot, pct: Math.round((ly / tot) * 99) })
        );
        const tRen = performance.now() - tRen0;
        self.postMessage(
          { type: "result", reqId: msg.reqId, mode: "render_only", sHat, rgba, priorMs: 0, renMs: Math.round(tRen) },
          [rgba.buffer]
        );
      } else if (msg.type === "slerp_render") {
        const tRen0 = performance.now();
        const sHat = slerpStates(
          new Float32Array(msg.sA),
          new Float32Array(msg.sB),
          msg.alpha,
          renModel.meta.n_prefix,
          renModel.meta.state_dim
        );
        const w = new Float32Array(msg.w);
        const { rgba } = await renderOnePassRGB(
          renModel, gpu, sHat, w,
          (ly, tot) => self.postMessage({ type: "progress", phase: "render", step: ly, total: tot, pct: Math.round((ly / tot) * 99) })
        );
        const tRen = performance.now() - tRen0;
        self.postMessage(
          { type: "result", reqId: msg.reqId, mode: "slerp_render", sHat, rgba, priorMs: 0, renMs: Math.round(tRen) },
          [rgba.buffer]
        );
      }
    } catch (err) {
      self.postMessage({ type: "error", reqId: msg.reqId, message: String(err && err.message ? err.message : err) });
    }
  };
}
