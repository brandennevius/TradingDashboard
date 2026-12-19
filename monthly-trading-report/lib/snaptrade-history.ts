import { randomUUID } from "node:crypto";
import type { Pool } from "pg";
import { choices } from "./snaptrade-links";
import { type proposals, activityId } from "./snaptrade-apply";
import type { Activity } from "./snaptrade-preview";
import type { TradeExecution } from "./types";
import { HISTORICAL_PORTFOLIO_PREFIX } from "./historical-portfolio";

import { day, completedDay, accountHistory } from "./snaptrade-history-coverage";

export class HistoryError extends Error {}
const PAGE_SIZE = 1000;
const round = (n: number) => Number(n.toFixed(10));
const instant = (value: string) => Date.parse(value.length > 10 && !/(?:Z|[+-]\d{2}:?\d{2})$/i.test(value) ? value+"Z" : value);

export type HistoryRange = { start: string; end: string; name: string };
export function historyRange(start: unknown, end: unknown, name: unknown): HistoryRange {
  if (typeof start !== "string" || typeof end !== "string" || typeof name !== "string" ||
      (start && !day(start)) || !day(end) || end > completedDay() || (start && start > end) ||
      !name.trim() || name.trim().length > 80 || /[\x00-\x1f]/.test(name)) throw new HistoryError("Invalid date range or portfolio name.");
  return { start, end, name: name.trim() };
}

// Read every page before constructing trades. Never apply a partial result.
export async function readHistory(id: string, token: string, end: string, request = fetch) {
  const rows: Activity[] = [];
  const seen = new Set<string>();
  let total: number | undefined;
  const deadline = Date.now() + 45_000;
  do {
    const remaining = deadline - Date.now();
    if (remaining <= 0) throw new HistoryError("History request timed out. Retry later.");
    const url = new URL("https://api.snaptrade.com/accounts/" + encodeURIComponent(id) + "/transactions");
    url.search = new URLSearchParams({ endDate: end, limit: String(PAGE_SIZE), offset: String(rows.length) }).toString();
    const response = await request(url, { headers: { Authorization: "Bearer " + token }, cache: "no-store", redirect: "error", signal: AbortSignal.timeout(Math.min(remaining, 12000)) });
    if (!response.ok) throw new HistoryError("SnapTrade history request failed (HTTP " + response.status + ").");
    const result = await response.json();
    const count = Number(result.pagination?.total);
    if (!Array.isArray(result.data) || !Number.isSafeInteger(count) || count < 0 ||
        (total !== undefined && total !== count) || Number(result.pagination?.offset) !== rows.length ||
        (!result.data.length && rows.length < count) || rows.length + result.data.length > count)
      throw new HistoryError("Broker history was incomplete or changed. Retry the preview.");
    total = count;
    for (const row of result.data) {
      if (!row || typeof row !== "object") throw new HistoryError("Invalid transaction response.");
      if (row.transaction_id) {
        if (seen.has(row.transaction_id)) throw new HistoryError("Broker history contains duplicate transaction IDs. Retry the preview.");
        seen.add(row.transaction_id);
      }
      rows.push(row);
    }
  } while (rows.length < total!);
  return rows;
}

// Calculate a complete long lifecycle using weighted average cost and entry fees.
// UTC dates are preserved. Opposite-side fills with an identical timestamp require review.
function longCycle(fills: Activity[], symbol: string, key: string) {
  const executions: TradeExecution[] = [];
  let quantity = 0, basis = 0, entryFees = 0, bought = 0, cost = 0, proceeds = 0, fees = 0;
  for (const [i, fill] of fills.entries()) {
    if (i && instant(fills[i-1].date!) === instant(fill.date!) && fills[i-1].type !== fill.type) return null;
    const shares = Math.abs(Number(fill.units)), price = Number(fill.price), commission = Number(fill.fee);
    const buy = fill.type === "BUY";
    let pnl = 0;
    if (buy) {
      quantity = round(quantity + shares); basis += shares * price; entryFees += commission;
      bought += shares; cost += shares * price;
    } else {
      if (shares > quantity + 1e-9) return null;
      const fraction = Math.min(1, shares / quantity);
      pnl = round(shares * price - basis * fraction - entryFees * fraction - commission);
      basis *= 1-fraction; entryFees *= 1-fraction; quantity = round(quantity-shares); proceeds += shares*price;
    }
    fees += commission;
    const id = activityId(key, fill);
    const timestamp = new Date(instant(fill.date!));
    executions.push({ id, sourceKey: "snaptrade:"+id, source: "snaptrade", type: buy ? "ENTRY" : "EXIT", side: "LONG", date: timestamp.toISOString().slice(0,10), time: "", shares, price, commission, pnl });
  }
  if (!bought) return null;
  const pnl = quantity ? round(executions.reduce((sum, execution) => sum + execution.pnl, 0)) : round(proceeds-cost-fees);
  return { symbol, executions, quantity, remainingBasis: quantity ? basis / quantity : 0,
    shares: round(bought), entry: round(cost/bought), exit: bought>quantity ? round(proceeds/(bought-quantity)) : 0,
    start: executions[0].date, end: quantity ? "" : executions.at(-1)!.date,
    fees: round(fees), pnl, status: quantity ? "OPEN" : pnl > 0 ? "WIN" : pnl < 0 ? "LOSS" : "BREAKEVEN", percent: round(pnl/cost*100) };
}

// Reconstruct independently closed long cycles.
// A leading sell, split, unsupported fill, or ambiguous lifecycle excludes that symbol.
export const sandboxInvestmentKinds = ["stock", "etf", "crypto", "mutualfund"] as const;
export function reconstructHistory(rows: Activity[], key: string, range: Pick<HistoryRange, "start" | "end">, kinds: readonly string[] = ["stock","etf"]) {
  const groups = new Map<string, Activity[]>();
  const unsupported = new Set<string>();
  for (const row of rows) {
    const symbol = String(row.instrument?.symbol || "").trim().toUpperCase();
    if (!symbol) continue;
    if (["BUY", "SELL"].includes(row.type || "")) {
      const fills = groups.get(symbol) || [];
      fills.push(row);
      groups.set(symbol, fills);
    } else if (!["DIVIDEND", "SUBSTITUTE_DIVIDEND", "INTEREST", "FEE", "CAPITAL_GAINS_LONG", "CAPITAL_GAINS_SHORT"].includes(row.type || "")) {
      unsupported.add(symbol);
    }
  }
  const trades: ReturnType<typeof proposals> = [];
  const review: string[] = [];
  const openCycles = new Map<string, NonNullable<ReturnType<typeof longCycle>>>();
  let outsideRange = 0;
  for (const [symbol, fills] of groups) {
    const identities = fills.map(fill => activityId(key, fill));
    if (unsupported.has(symbol) || new Set(identities).size !== fills.length ||
        fills.some(fill => !fill.date || !day(fill.date.slice(0, 10)) || !Number.isFinite(instant(fill.date)) || new Date(instant(fill.date)).toISOString().slice(0, 10) > range.end ||
          !kinds.includes(fill.instrument?.kind || "") || fill.instrument?.currency !== "USD" ||
          !Number.isFinite(Number(fill.units)) || Number(fill.units) === 0 || !Number.isFinite(Number(fill.price)) || Number(fill.price) <= 0 ||
          fill.fee == null || !Number.isFinite(Number(fill.fee)) || Number(fill.fee) < 0)) {
      review.push(symbol); continue;
    }
    fills.sort((a, b) => instant(a.date!) - instant(b.date!));
    if (fills.some((fill, i) => i > 0 && instant(fills[i-1].date!) === instant(fill.date!) && fills[i-1].type !== fill.type)) { review.push(symbol); continue; }
    const candidates: typeof trades = [];
    let cycle: Activity[] = [], quantity = 0, invalid = false;
    for (const fill of fills) {
      quantity = round(quantity + (fill.type === "BUY" ? 1 : -1) * Math.abs(Number(fill.units)));
      cycle.push(fill);
      if (quantity < 0) { invalid = true; break; }
      if (quantity !== 0) continue;
      const candidate = longCycle(cycle, symbol, key);
      if (!candidate || candidate.quantity) { invalid = true; break; }
      if (!range.start || candidate.start >= range.start) {
        const {quantity: _quantity,remainingBasis: _basis,...trade}=candidate;
        candidates.push(trade);
      }
      else outsideRange++;
      cycle = [];
    }
    if (invalid) { review.push(symbol); continue; }
    if (cycle.length) {
      review.push(symbol + " (open at end date)");
      const open=longCycle(cycle,symbol,key);
      if(open && open.quantity>0)openCycles.set(symbol,open);
    }
    trades.push(...candidates);
  }
  return { trades: trades.sort((a, b) => a.start.localeCompare(b.start)), review, outsideRange, openCycles };
}

async function prepareHistory(db: Pool) {
  await db.query(`CREATE TABLE IF NOT EXISTS snaptrade_history_previews (
    id text PRIMARY KEY, portfolio text NOT NULL, trades jsonb NOT NULL, expires timestamptz NOT NULL
  ); ALTER TABLE snaptrade_history_previews ENABLE ROW LEVEL SECURITY`);
}

export async function historyPreview(db: Pool, key: string, accounts: unknown[], token: string, range: HistoryRange, request = fetch) {
  const account = accounts.find(a => choices([a], process.env.APP_SECRET!)[0]?.key === key);
  if (!account) throw new HistoryError("The selected brokerage account is no longer available.");
  const coverage = accountHistory(account);
  if (!coverage.initialComplete) throw new HistoryError("SnapTrade is still loading this account’s initial history. Try again later.");
  if (coverage.last && range.end > coverage.last) throw new HistoryError("Choose an end date on or before the last synced date (" + coverage.last + ").");
  if (coverage.first && range.start && range.start < coverage.first) throw new HistoryError("The earliest available transaction is " + coverage.first + ". Choose that date or later.");
  const portfolio = HISTORICAL_PORTFOLIO_PREFIX + range.name;
  const rows = await readHistory((account as { id: string }).id, token, range.end, request);
  const { trades, review, outsideRange } = reconstructHistory(rows, key, range);
  await prepareHistory(db);
  await db.query("DELETE FROM snaptrade_history_previews WHERE expires <= now()");
  const ticket = randomUUID();
  if (trades.length) await db.query("INSERT INTO snaptrade_history_previews(id,portfolio,trades,expires) VALUES($1,$2,$3::jsonb,now()+interval '15 minutes')", [ticket, portfolio, JSON.stringify(trades)]);
  return { ticket, portfolio, range, coverage, total: rows.length, trades, review, outsideRange };
}

export async function applyHistory(db: Pool, ticket: string) {
  const client = await db.connect();
  try {
    await client.query("BEGIN");
    await client.query("SET LOCAL lock_timeout='5s'");
    await client.query("SELECT pg_advisory_xact_lock(hashtext('broker-import-settings'))");
    const plan = (await client.query("SELECT portfolio,trades FROM snaptrade_history_previews WHERE id=$1 AND expires>now() FOR UPDATE", [ticket])).rows[0];
    if (!plan || !Array.isArray(plan.trades) || !plan.trades.length) throw new HistoryError("Preview expired. Start a new historical import.");
    const { portfolio, trades } = plan as { portfolio: string; trades: ReturnType<typeof proposals> };
    await client.query("INSERT INTO app_settings(key,value) VALUES ('branden_portfolio_names','{\"portfolios\":[],\"defaultPortfolio\":\"\"}'::jsonb) ON CONFLICT DO NOTHING");
    const settings = (await client.query("SELECT value FROM app_settings WHERE key='branden_portfolio_names' FOR UPDATE")).rows[0].value;
    await client.query("LOCK TABLE trade_logs IN SHARE ROW EXCLUSIVE MODE");
    const names: string[] = Array.isArray(settings) ? settings : settings.portfolios || [];
    if (names.some(name => name.toLowerCase() === portfolio.toLowerCase()) || (await client.query("SELECT 1 FROM trade_logs WHERE user_id='branden' AND lower(portfolio_tag)=lower($1) LIMIT 1", [portfolio])).rowCount)
      throw new HistoryError("That historical portfolio already exists. Choose a new name.");
    for (const trade of trades) {
      await client.query(`INSERT INTO trade_logs(id,user_id,portfolio_tag,import_source,import_row_key,symbol,side,status,entry_date,exit_date,
        avg_entry,exit_price,shares,commission,pnl,return_percent,days_in_trade,executions)
        VALUES($1,'branden',$2,'snaptrade-history',$3,$4,'LONG',$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15::jsonb)`,
        [randomUUID(), portfolio, trade.executions[0].sourceKey, trade.symbol, trade.status, trade.start, trade.end, trade.entry, trade.exit, trade.shares, trade.fees, trade.pnl, trade.percent,
          Math.floor((Date.parse(trade.end)-Date.parse(trade.start))/86400000), JSON.stringify(trade.executions)]);
    }
    await client.query("UPDATE app_settings SET value=$1::jsonb,updated_at=now() WHERE key='branden_portfolio_names'", [JSON.stringify({ ...(Array.isArray(settings) ? {} : settings), portfolios: [...names, portfolio], defaultPortfolio: settings.defaultPortfolio || "" })]);
    await client.query("DELETE FROM snaptrade_history_previews WHERE id=$1", [ticket]);
    await client.query("COMMIT");
    return trades.length;
  } catch(error) { await client.query("ROLLBACK"); throw error; }
  finally { client.release(); }
}

const escape = (value: unknown) => String(value).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
export function renderHistory(report: Awaited<ReturnType<typeof historyPreview>>, simulated = false, activity?: Activity[]) {
  const { portfolio, coverage, range, trades, review, outsideRange, total, ticket } = report;
  const rows = trades.map(t => `<tr><td>${escape(t.symbol)}</td><td>${t.start}</td><td>${t.end}</td><td>${t.shares}</td><td>${t.entry.toFixed(2)}</td><td>${t.exit.toFixed(2)}</td><td>${t.pnl.toFixed(2)}</td></tr>`).join("");
  const netPnl=trades.reduce((total,t)=>total+t.pnl,0).toFixed(2);
  const activityRows=activity?.filter(t=>!range.start || (t.date||"").slice(0,10)>=range.start).map(t=>`<tr><td>${escape(t.date?.slice(0,10)||"—")}</td><td>${escape(t.type?.replaceAll("_"," ")||"—")}</td><td>${escape(t.instrument?.symbol||"—")}</td><td>${escape(t.units && Number(t.units)!==0?t.units:"—")}</td><td>${escape(t.price && Number(t.price)!==0?t.price:"—")}</td><td>${escape(t.fee??"—")}</td></tr>`).join("");
  const activityTable=activity ? `<h2>Brokerage activity</h2><p>Transactions returned by SnapTrade for the selected dates. Quantities retain their broker-reported sign.</p><div class="table"><table><thead><tr><th>Date (UTC)</th><th>Activity</th><th>Symbol</th><th>Units</th><th>Price</th><th>Fee</th></tr></thead><tbody>${activityRows}</tbody></table></div>` : "";
  const action=trades.length ? `<form method="post" action="/api/snaptrade/history">
    <input type="hidden" name="ticket" value="${ticket}">
    <label><input required type="checkbox" name="confirm" value="yes"> I verified these trades and want to create this separate analysis portfolio.</label>
    <button type="submit">Import ${trades.length} trades</button></form>` : "<p>No complete trades in this range.</p>";
  return historyPage(`<h1>${escape(portfolio)}</h1>
    ${simulated ? "<p>SnapTrade Sandbox transaction history. This import is local to your demo session.</p>" : ""}
    <p>${escape(range.start || coverage.first || "Earliest available")} through ${range.end} UTC · ${total} transactions examined</p>
    <p><strong>${trades.length} closed trades</strong> · $${netPnl} net P&amp;L · ${outsideRange} earlier closed trades excluded</p>
    <p>Available history: ${escape(coverage.first || "Unknown")} through ${escape(coverage.last || "Unknown")}. Only complete USD ${simulated ? "stock, ETF, crypto and mutual fund" : "stock and ETF"} long cycles are imported. Verify the opening position was flat in the available history. Account-level cash transfers and historical equity are excluded. Missing fills, shorts, ambiguous timestamps, open positions and unsupported activity require review.</p>
    ${review.length ? `<p><strong>Review:</strong> ${escape(review.join(", "))}</p>` : ""}
    ${trades.length || !simulated ? `<div class="table"><table><thead><tr><th>Symbol</th><th>Entry</th><th>Exit</th><th>Shares</th><th>Entry price</th><th>Exit price</th><th>Net P&amp;L</th></tr></thead><tbody>${rows}</tbody></table></div>` : ""}
    ${action}
    ${activityTable}`);
}
export function historyPage(content: string, status=200) {
  return new Response(`<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Historical import</title><style>body{max-width:1100px;margin:40px auto;padding:0 24px;background:#f5f8f4;color:#203c35;font:16px/1.5 system-ui}h1{font-size:30px}p{max-width:900px}a{color:#18634f}.table{max-height:55vh;overflow:auto;background:white;border:1px solid #d0ddd2;border-radius:8px}table{width:100%;border-collapse:collapse}th{position:sticky;top:0;background:#edf3ed}td,th{text-align:left;padding:10px;border-bottom:1px solid #e2e9e2;white-space:nowrap}form{display:flex;flex-wrap:wrap;gap:18px;align-items:center;margin:24px 0}button{background:#18634f;color:white;border:0;border-radius:6px;padding:12px 18px;font:inherit;cursor:pointer}</style><a href="/journal/branden/settings">← Back to Settings</a>${content}</html>`, { status, headers: { "Content-Type":"text/html; charset=utf-8", "Cache-Control":"private, no-store", "Referrer-Policy":"no-referrer", "Content-Security-Policy":"default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'" } });
}
export function historyError(error: unknown) { return historyPage(`<h1>Historical import unavailable</h1><p>${escape(error instanceof HistoryError ? error.message : "Retry the import preview.")}</p>`, 400); }
