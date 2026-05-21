// POST /api/complete — mark a session as finished, return summary
// NOTE: No imports — Pages Functions must be self-contained.

function jsonResp(data, status=200) {
  return new Response(JSON.stringify(data), {
    status, headers: {"Content-Type":"application/json"}
  });
}
function errResp(msg, status=400) { return jsonResp({error: msg}, status); }

export async function onRequestPost({request, env}) {
  const body = await request.json().catch(() => null);
  if (!body?.session_id) return errResp("Missing session_id");

  const {session_id} = body;

  const session = await env.DB.prepare(
    "SELECT session_id, completed_at FROM sessions WHERE session_id = ?"
  ).bind(session_id).first();
  if (!session) return errResp("Session not found", 404);
  if (session.completed_at) return jsonResp({already_complete: true});

  await env.DB.prepare(
    "UPDATE sessions SET completed_at = ? WHERE session_id = ?"
  ).bind(Date.now(), session_id).run();

  const {results: answers} = await env.DB.prepare(
    `SELECT r.question_index, r.pred, r.is_correct, sq.eps, sq.orig_question,
            sq.corrupted_question, sq.gold
     FROM responses r
     JOIN session_questions sq
       ON sq.session_id = r.session_id AND sq.question_index = r.question_index
     WHERE r.session_id = ?
     ORDER BY r.question_index`
  ).bind(session_id).all();

  const total = answers.length;
  const correct = answers.filter(a => a.is_correct).length;
  return jsonResp({total, correct, answers});
}
