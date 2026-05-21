// POST /api/response — record one human answer
// NOTE: No imports — Pages Functions must be self-contained.

function jsonResp(data, status=200) {
  return new Response(JSON.stringify(data), {
    status, headers: {"Content-Type":"application/json"}
  });
}
function errResp(msg, status=400) { return jsonResp({error: msg}, status); }

export async function onRequestPost({request, env}) {
  const body = await request.json().catch(() => null);
  if (!body) return errResp("Invalid JSON");

  const {session_id, question_index, pred, response_time_ms} = body;
  if (!session_id || question_index == null) {
    return errResp("Missing session_id or question_index");
  }

  const sq = await env.DB.prepare(
    "SELECT * FROM session_questions WHERE session_id = ? AND question_index = ?"
  ).bind(session_id, question_index).first();
  if (!sq) return errResp("Question not found", 404);

  const existing = await env.DB.prepare(
    "SELECT id FROM responses WHERE session_id = ? AND question_index = ?"
  ).bind(session_id, question_index).first();
  if (existing) return errResp("Already answered", 409);

  const predInt = pred != null ? parseInt(pred, 10) : null;
  const isCorrect = predInt !== null && predInt === sq.gold ? 1 : 0;

  await env.DB.prepare(
    `INSERT INTO responses
       (session_id, question_index, pred, is_correct, response_time_ms, submitted_at)
     VALUES (?, ?, ?, ?, ?, ?)`
  ).bind(session_id, question_index, predInt, isCorrect, response_time_ms ?? null, Date.now()).run();

  return jsonResp({is_correct: isCorrect === 1, gold: sq.gold});
}
