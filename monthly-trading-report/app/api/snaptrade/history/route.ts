import { NextRequest, NextResponse } from "next/server";
import { getSessionUser } from "@/lib/auth";
import { getPool } from "@/lib/store";
import { access } from "@/lib/snaptrade-daily";
import { choices } from "@/lib/snaptrade-links";
import { accountHistory } from "@/lib/snaptrade-history-coverage";
import { settings } from "@/lib/snaptrade-check";
import { applyHistory, HistoryError, historyError, historyRange, historyPreview, renderHistory } from "@/lib/snaptrade-history";

export const maxDuration = 90;

export async function POST(req: NextRequest) {
  const user = await getSessionUser();
  const origin = req.nextUrl.origin;
  if (user?.id !== "branden" || user.readOnly || req.headers.get("origin") !== origin) return new Response(null, { status: 403 });
  const db = getPool();
  if (!db) return new Response(null, { status: 503 });
  try {
    const form = await req.formData();
    const ticket = String(form.get("ticket") || "");
    if (ticket) {
      if (form.get("confirm") !== "yes" || !/^[a-f0-9-]{36}$/.test(ticket)) return new Response(null, { status: 400 });
      const count = await applyHistory(db, ticket);
      return NextResponse.redirect(new URL(settings + "?snaptrade=history-imported-" + count, origin), 303);
    }
    const key = String(form.get("preview") || "");
    if (!/^[a-f0-9]{64}$/.test(key)) return new Response(null, { status: 400 });
    const grant = await access(db, key, false, fetch);
    const response = await fetch("https://api.snaptrade.com/accounts/all", { headers: { Authorization: "Bearer " + grant.token }, cache: "no-store", redirect: "error", signal: AbortSignal.timeout(9000) });
    if (!response.ok) throw new HistoryError("Authorization has expired. Reconnect the account and retry.");
    const { results } = await response.json();
    if (!Array.isArray(results)) throw new HistoryError("SnapTrade returned an unexpected account list.");
    if(form.get("action")==="coverage") {
      const account=results.find((row:unknown)=>choices([row],process.env.APP_SECRET!)[0]?.key===key);
      if(!account) throw new HistoryError("Account unavailable.");
      const coverage=accountHistory(account);
      return NextResponse.json(coverage,{headers:{"Cache-Control":"private, no-store"}});
    }
    const range = historyRange(form.get("start"), form.get("end"), form.get("name"));
    return renderHistory(await historyPreview(db, key, results, grant.token, range));
  } catch (error) { return historyError(error); }
}
