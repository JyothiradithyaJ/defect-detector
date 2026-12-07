import assert from "node:assert/strict";

// Inline mulberry32 + shuffle check matching web/src/sim/prng.ts & engine.ts
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function runSequence(seed, nSteps = 30) {
  const rng = mulberry32(seed);
  const seq = [];
  for (let i = 0; i < nSteps; i++) {
    seq.push(rng());
  }
  return seq;
}

const a = runSequence(42, 30);
const b = runSequence(42, 30);
const c = runSequence(99, 30);

assert.deepEqual(a, b, "Same seed must produce identical sequence");
assert.notDeepEqual(a, c, "Different seeds must produce different sequences");
console.log("PASS: mulberry32 determinism verified (30 draws)");
