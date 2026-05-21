// GET /api/export/summary — human summary CSV matching results/summary_*.csv format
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

  const sql = completedOnly
    ? `SELECT sq.eps, r.is_correct, sq.edit_dist_norm, r.session_id
       FROM responses r
       JOIN session_questions sq
         ON sq.session_id = r.session_id AND sq.question_index = r.question_index
       JOIN sessions s ON s.session_id = r.session_id
       WHERE s.completed_at IS NOT NULL
       ORDER BY sq.eps`
    : `SELECT sq.eps, r.is_correct, sq.edit_dist_norm, r.session_id
       FROM responses r
       JOIN session_questions sq
         ON sq.session_id = r.session_id AND sq.question_index = r.question_index
       ORDER BY sq.eps`;

  const {results, error} = await env.DB.prepare(sql).all();
  if (error) return errResp("DB error: " + error, 500);

  const byEps = {};
  for (const row of results) {
    if (!byEps[row.eps]) byEps[row.eps] = {sessions: new Set(), correct: [], editNorm: []};
    byEps[row.eps].sessions.add(row.session_id);
    byEps[row.eps].correct.push(row.is_correct);
    byEps[row.eps].editNorm.push(row.edit_dist_norm);
  }

  const lines = ["model,eps,draws_per_eps,acc_mean,acc_std,mean_edit_norm"];
  for (const eps of Object.keys(byEps).map(Number).sort((a,b)=>a-b)) {
    const {sessions, correct, editNorm} = byEps[eps];
    const n = correct.length;
    const mean = correct.reduce((s,v)=>s+v,0) / n;
    const variance = correct.reduce((s,v)=>s+(v-mean)**2,0) / n;
    const std = Math.sqrt(variance);
    const meanEdit = editNorm.reduce((s,v)=>s+v,0) / n;
    lines.push(`human,${eps},${sessions.size},${mean},${std},${meanEdit}`);
  }

  return new Response(lines.join("\n") + "\n", {
    headers: {
      "Content-Type": "text/csv; charset=utf-8",
      "Content-Disposition": 'attachment; filename="summary_human.csv"',
    },
  });
}
