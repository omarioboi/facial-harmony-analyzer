// Convert TF.js binary weight shards into plain JSON numbers (one tensor per line),
// then rebuild the binary from that JSON with the same code the page uses and compare hashes.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';

const root = process.argv[2];
const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);

// --- same functions as in index.html ---
function toHalf(v) {
  f32[0] = v; const x = u32[0], s = (x >>> 16) & 0x8000, ef = (x >>> 23) & 0xff; let m = x & 0x7fffff;
  if (ef === 0xff) return s | 0x7c00 | (m ? 0x200 : 0);
  const e = ef - 112;
  if (e >= 31) return s | 0x7c00;
  if (e <= 0) {
    if (e < -10) return s;
    m |= 0x800000; const sh = 14 - e; let h = m >>> sh; const rem = m & ((1 << sh) - 1), half = 1 << (sh - 1);
    if (rem > half || (rem === half && (h & 1))) h++;
    return s | h;
  }
  let h = (e << 10) | (m >>> 13); const rem = m & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && (h & 1))) h++;
  return s | h;
}
function packWeights(specs, recs) {
  const width = w => w.quantization ? ({ float16: 2, uint16: 2, uint8: 1 })[w.quantization.dtype] : ({ float32: 4, int32: 4, bool: 1 })[w.dtype];
  let total = 0;
  specs.forEach((w, i) => {
    const n = w.shape.reduce((a, b) => a * b, 1), bw = width(w);
    if (!bw || (w.quantization && w.quantization.dtype !== 'float16')) throw new Error('unsupported weight encoding: ' + w.name);
    if (recs[i].name !== w.name || recs[i].values.length !== n) throw new Error('weights.json does not match the manifest at ' + w.name);
    total += n * bw;
  });
  const buf = new ArrayBuffer(total), dv = new DataView(buf); let o = 0;
  specs.forEach((w, i) => {
    const v = recs[i].values;
    if (w.quantization) for (let k = 0; k < v.length; k++, o += 2) dv.setUint16(o, toHalf(v[k]), true);
    else if (w.dtype === 'float32') for (let k = 0; k < v.length; k++, o += 4) dv.setFloat32(o, v[k], true);
    else if (w.dtype === 'int32') for (let k = 0; k < v.length; k++, o += 4) dv.setInt32(o, v[k], true);
    else for (let k = 0; k < v.length; k++, o += 1) dv.setUint8(o, v[k] ? 1 : 0);
  });
  return buf;
}
// --- end shared ---

function fromHalf(h) {
  const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}
function shortest(h) {
  const v = fromHalf(h);
  if (!Number.isFinite(v)) throw new Error('non-finite weight');
  if (v === 0) return (h & 0x8000) ? '-0' : '0';
  for (let p = 1; p <= 6; p++) { const c = Number(v.toPrecision(p)); if (toHalf(c) === h) return String(c); }
  return String(v);
}

for (const m of ['detector', 'landmark', 'movenet']) {
  const dir = path.join(root, 'models', m);
  const mj = JSON.parse(fs.readFileSync(path.join(dir, 'model.json'), 'utf8'));
  const specs = mj.weightsManifest.flatMap(g => g.weights);
  const bin = Buffer.concat(mj.weightsManifest.flatMap(g => g.paths).map(p => fs.readFileSync(path.join(dir, p))));
  const dv = new DataView(bin.buffer, bin.byteOffset, bin.byteLength);
  let o = 0; const lines = [];
  for (const w of specs) {
    const n = w.shape.reduce((a, b) => a * b, 1), vals = new Array(n);
    if (w.quantization) {
      if (w.quantization.dtype !== 'float16') throw new Error('unexpected quantization ' + w.name);
      for (let k = 0; k < n; k++, o += 2) vals[k] = shortest(dv.getUint16(o, true));
    } else if (w.dtype === 'int32') { for (let k = 0; k < n; k++, o += 4) vals[k] = String(dv.getInt32(o, true)); }
    else throw new Error('unexpected dtype ' + w.dtype + ' ' + w.name);
    lines.push('{"name":' + JSON.stringify(w.name) + ',"values":[' + vals.join(',') + ']}');
  }
  if (o !== bin.byteLength) throw new Error(m + ': consumed ' + o + ' of ' + bin.byteLength);
  const out = '[\n' + lines.join(',\n') + '\n]\n';
  fs.writeFileSync(path.join(dir, 'weights.json'), out);
  // round trip
  const rebuilt = Buffer.from(packWeights(specs, JSON.parse(out)));
  const h = b => crypto.createHash('sha256').update(b).digest('hex');
  console.log(m, 'binary', bin.byteLength, 'json', out.length, 'identical:', h(rebuilt) === h(bin), h(bin).slice(0, 12));
}
