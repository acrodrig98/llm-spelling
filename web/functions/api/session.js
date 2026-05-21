// POST /api/session — create a new session and return the pre-computed question list
// GET  /api/session?id=<session_id> — recover a session (for page refresh)
//
// NOTE: No imports — Pages Functions must be self-contained.

const QUESTIONS = [
  ["two plus three",5],["eight plus one",9],["seven plus six",13],
  ["fourteen plus five",19],["twenty plus eleven",31],["thirty three plus eight",41],
  ["forty plus seventeen",57],["twelve plus twenty six",38],["fifty one plus nine",60],
  ["six plus forty four",50],["twelve minus four",8],["eleven minus seven",4],
  ["twenty minus thirteen",7],["thirty minus nine",21],["fifty minus twenty two",28],
  ["forty five minus six",39],["sixty minus thirty one",29],["eighteen minus five",13],
  ["twenty seven minus eight",19],["forty minus fifteen",25],["five times three",15],
  ["nine times two",18],["six times eight",48],["four times seven",28],
  ["three times eleven",33],["seven times five",35],["eight times nine",72],
  ["two times twelve",24],["six times six",36],["four times four",16],
  ["twenty divided by five",4],["sixteen divided by four",4],["thirty divided by six",5],
  ["forty two divided by seven",6],["sixty divided by twelve",5],
  ["eighty one divided by nine",9],["twenty four divided by eight",3],
  ["fifty divided by ten",5],["thirty six divided by four",9],
  ["forty eight divided by six",8],["three squared",9],["two cubed",8],
  ["double seven",14],["half of thirty",15],["triple four",12],
  ["square root of sixteen",4],["square root of twenty five",5],
  ["one dozen",12],["a score",20],["a gross divided by twelve",12],
];

// linspace(0.0, 0.45, 19)
const EPS_VALUES = Array.from({length:19}, (_,i) => Math.round((i*0.45/18)*1e9)/1e9);
const ALPHABET = "abcdefghijklmnopqrstuvwxyz";

function mulberry32(seed) {
  return function() {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let z = seed;
    z = Math.imul(z ^ (z >>> 15), z | 1);
    z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
    return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
  };
}

function corruptLetters(text, eps, rng) {
  const chars = text.split("");
  for (let i = 0; i < chars.length; i++) {
    const ch = chars[i];
    if (ALPHABET.includes(ch.toLowerCase()) && rng() < eps) {
      const others = ALPHABET.replace(ch.toLowerCase(), "");
      const rep = others[Math.floor(rng() * others.length)];
      chars[i] = ch === ch.toUpperCase() ? rep.toUpperCase() : rep;
    }
  }
  return chars.join("");
}

function levenshtein(a, b) {
  const dp = Array.from({length: b.length+1}, (_,i) => i);
  for (let i = 1; i <= a.length; i++) {
    let prev = dp[0]; dp[0] = i;
    for (let j = 1; j <= b.length; j++) {
      const tmp = dp[j];
      dp[j] = a[i-1]===b[j-1] ? prev : 1+Math.min(prev, dp[j], dp[j-1]);
      prev = tmp;
    }
  }
  return dp[b.length];
}

function uuidv4() {
  const b = new Uint8Array(16);
  crypto.getRandomValues(b);
  b[6] = (b[6] & 0x0f) | 0x40;
  b[8] = (b[8] & 0x3f) | 0x80;
  const h = [...b].map(x => x.toString(16).padStart(2,"0"));
  return `${h.slice(0,4).join("")}-${h.slice(4,6).join("")}-${h.slice(6,8).join("")}-${h.slice(8,10).join("")}-${h.slice(10).join("")}`;
}

function shuffle(arr, rng) {
  for (let i = arr.length-1; i > 0; i--) {
    const j = Math.floor(rng() * (i+1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

function jsonResp(data, status=200) {
  return new Response(JSON.stringify(data), {
    status, headers: {"Content-Type":"application/json"}
  });
}
function errResp(msg, status=400) { return jsonResp({error: msg}, status); }

// ─────────────────────────────────────────────────────────────────────────────

export async function onRequestPost({request, env}) {
  const body = await request.json().catch(() => ({}));
  const userAgent = body.user_agent ?? request.headers.get("User-Agent") ?? "";

  const sessionId = uuidv4();
  const now = Date.now();

  const seed = new Uint32Array(1);
  crypto.getRandomValues(seed);
  const rng = mulberry32(seed[0]);

  const epsShuffled = shuffle([...EPS_VALUES], rng);

  const plan = epsShuffled.map((eps, idx) => {
    const qi = Math.floor(rng() * QUESTIONS.length);
    const [origQ, gold] = QUESTIONS[qi];
    const corrupted = corruptLetters(origQ, eps, rng);
    const ed = levenshtein(origQ, corrupted);
    return {
      question_index: idx,
      qid: qi + 1,
      orig_question: origQ,
      corrupted_question: corrupted,
      eps,
      gold,
      edit_dist: ed,
      edit_dist_norm: ed / Math.max(origQ.length, 1),
    };
  });

  await env.DB.prepare(
    "INSERT INTO sessions (session_id, started_at, user_agent) VALUES (?, ?, ?)"
  ).bind(sessionId, now, userAgent).run();

  const stmt = env.DB.prepare(
    `INSERT INTO session_questions
       (session_id, question_index, qid, orig_question, corrupted_question,
        eps, gold, edit_dist, edit_dist_norm)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`
  );
  await env.DB.batch(
    plan.map(p => stmt.bind(
      sessionId, p.question_index, p.qid, p.orig_question,
      p.corrupted_question, p.eps, p.gold, p.edit_dist, p.edit_dist_norm
    ))
  );

  return jsonResp({session_id: sessionId, questions: plan});
}

export async function onRequestGet({request, env}) {
  const url = new URL(request.url);
  const sessionId = url.searchParams.get("id");
  if (!sessionId) return errResp("Missing ?id=", 400);

  const session = await env.DB.prepare(
    "SELECT * FROM sessions WHERE session_id = ?"
  ).bind(sessionId).first();
  if (!session) return errResp("Session not found", 404);

  const {results: plan} = await env.DB.prepare(
    "SELECT * FROM session_questions WHERE session_id = ? ORDER BY question_index"
  ).bind(sessionId).all();

  const {results: answered} = await env.DB.prepare(
    "SELECT question_index FROM responses WHERE session_id = ?"
  ).bind(sessionId).all();

  return jsonResp({
    session_id: sessionId,
    completed: session.completed_at !== null,
    questions: plan,
    answered_indices: answered.map(r => r.question_index),
  });
}
