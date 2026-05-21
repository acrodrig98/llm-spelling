// GET /api/export/trace — human trace CSV matching results/trace_*.csv format
// ?completed=0  to include incomplete sessions (default: completed only)
// NOTE: No imports — Pages Functions must be self-contained.

function errResp(msg, status=400) {
  return new Response(JSON.stringify({error: msg}), {
    status, headers: {"Content-Type":"application/json"}
  });
}

export async function onRequestGet({request, env}) {
  const url = new URL(request.url);
  const completedOnly = url.searchParams.get("completed") !== "0";

  const whereClause = completedOnly ? "WHERE s.completed_at IS NOT NULL" : "";

  // ROW_NUMBER gives sequential draw index per eps bucket, ordered by session start
  const sql = `
    SELECT
      sq.eps,
      (ROW_NUMBER() OVER (PARTITION BY sq.eps ORDER BY s.started_at) - 1) AS draw,
      sq.qid,
      sq.orig_question,
      sq.corrupted_question,
      sq.edit_dist,
      sq.edit_dist_norm,
      sq.gold,
      r.pred,
      r.is_correct,
      r.response_time_ms,
      r.submitted_at
    FROM responses r
    JOIN session_questions sq
      ON sq.session_id = r.session_id AND sq.question_index = r.question_index
    JOIN sessions s ON s.session_id = r.session_id
    ${whereClause}
    ORDER BY sq.eps, draw, sq.qid`;

  const {results, error} = await env.DB.prepare(sql).all();
  if (error) return errResp("DB error: " + error, 500);

  const header = "model,eps,draw,qid,orig_question,corrupted_question,edit_dist,edit_dist_norm,gold,pred,is_correct,response_time_ms,submitted_at";
  const lines = [header];
  for (const r of results) {
    lines.push(
      `human,${r.eps},${r.draw},${r.qid},"${r.orig_question}","${r.corrupted_question}",` +
      `${r.edit_dist},${r.edit_dist_norm},${r.gold},${r.pred ?? ""},` +
      `${r.is_correct ? "True" : "False"},${r.response_time_ms ?? ""},${r.submitted_at}`
    );
  }

  return new Response(lines.join("\n") + "\n", {
    headers: {
      "Content-Type": "text/csv; charset=utf-8",
      "Content-Disposition": 'attachment; filename="trace_human.csv"',
    },
  });
}
