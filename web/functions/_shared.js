// _shared.js — Question bank, corruption logic, and helpers shared across all API functions.
// Exact port of config.py and sweep.py.

export const QUESTIONS = [
  // Addition
  ["two plus three",              5],
  ["eight plus one",              9],
  ["seven plus six",             13],
  ["fourteen plus five",         19],
  ["twenty plus eleven",         31],
  ["thirty three plus eight",    41],
  ["forty plus seventeen",       57],
  ["twelve plus twenty six",     38],
  ["fifty one plus nine",        60],
  ["six plus forty four",        50],
  // Subtraction
  ["twelve minus four",           8],
  ["eleven minus seven",          4],
  ["twenty minus thirteen",       7],
  ["thirty minus nine",          21],
  ["fifty minus twenty two",     28],
  ["forty five minus six",       39],
  ["sixty minus thirty one",     29],
  ["eighteen minus five",        13],
  ["twenty seven minus eight",   19],
  ["forty minus fifteen",        25],
  // Multiplication
  ["five times three",           15],
  ["nine times two",             18],
  ["six times eight",            48],
  ["four times seven",           28],
  ["three times eleven",         33],
  ["seven times five",           35],
  ["eight times nine",           72],
  ["two times twelve",           24],
  ["six times six",              36],
  ["four times four",            16],
  // Division
  ["twenty divided by five",      4],
  ["sixteen divided by four",     4],
  ["thirty divided by six",       5],
  ["forty two divided by seven",  6],
  ["sixty divided by twelve",     5],
  ["eighty one divided by nine",  9],
  ["twenty four divided by eight", 3],
  ["fifty divided by ten",        5],
  ["thirty six divided by four",  9],
  ["forty eight divided by six",  8],
  // Mixed
  ["three squared",               9],
  ["two cubed",                   8],
  ["double seven",               14],
  ["half of thirty",             15],
  ["triple four",                12],
  ["square root of sixteen",      4],
  ["square root of twenty five",  5],
  ["one dozen",                  12],
  ["a score",                    20],
  ["a gross divided by twelve",  12],
];

// 19 epsilon values: linspace(0.0, 0.45, 19)
export const EPS_VALUES = Array.from({ length: 19 }, (_, i) => Math.round((i * 0.45 / 18) * 1e9) / 1e9);

const ALPHABET = "abcdefghijklmnopqrstuvwxyz";

// Mulberry32 — fast seeded PRNG, good enough for character corruption
function mulberry32(seed) {
  return function () {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let z = seed;
    z = Math.imul(z ^ (z >>> 15), z | 1);
    z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
    return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
  };
}

export function makePrng(seed) {
  return mulberry32(seed >>> 0);
}

// Port of config.py::corrupt_letters()
export function corruptLetters(text, eps, rng) {
  const chars = text.split("");
  for (let i = 0; i < chars.length; i++) {
    const ch = chars[i];
    if (ALPHABET.includes(ch.toLowerCase()) && rng() < eps) {
      const others = ALPHABET.replace(ch.toLowerCase(), "");
      const replacement = others[Math.floor(rng() * others.length)];
      chars[i] = ch === ch.toUpperCase() ? replacement.toUpperCase() : replacement;
    }
  }
  return chars.join("");
}

// Port of sweep.py::_levenshtein()
export function levenshtein(a, b) {
  const m = a.length, n = b.length;
  const dp = Array.from({ length: n + 1 }, (_, i) => i);
  for (let i = 1; i <= m; i++) {
    let prev = dp[0];
    dp[0] = i;
    for (let j = 1; j <= n; j++) {
      const temp = dp[j];
      dp[j] = a[i - 1] === b[j - 1] ? prev : 1 + Math.min(prev, dp[j], dp[j - 1]);
      prev = temp;
    }
  }
  return dp[n];
}

// Crypto-random UUID v4
export function uuidv4() {
  const b = new Uint8Array(16);
  crypto.getRandomValues(b);
  b[6] = (b[6] & 0x0f) | 0x40;
  b[8] = (b[8] & 0x3f) | 0x80;
  const h = [...b].map(x => x.toString(16).padStart(2, "0"));
  return `${h.slice(0, 4).join("")}-${h.slice(4, 6).join("")}-${h.slice(6, 8).join("")}-${h.slice(8, 10).join("")}-${h.slice(10).join("")}`;
}

// Fisher-Yates shuffle (in-place), returns array
export function shuffle(arr, rng) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

export function jsonResponse(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

export function errorResponse(msg, status = 400) {
  return jsonResponse({ error: msg }, status);
}
