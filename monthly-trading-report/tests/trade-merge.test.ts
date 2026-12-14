import test from "node:test";
import assert from "node:assert/strict";
import { buildMergedTrade, mergeTradeRecords, reconcileTradeMerges, undoTradeMerge } from "../lib/trade-merge";
import { parseCfStatementText, buildCfTradesFromExecutionHistory } from "../lib/cf-statement";
import { applyManualFieldsToCfStatementTrade } from "../lib/cf-import-reconciliation";
import { mergeCfExecutionHistory } from "../lib/cf-import-idempotency";
import type { TradeLogEntry } from "../lib/types";

function copper(): TradeLogEntry[] {
  const pnls = [46.21, 76.58, 59.57, 8.76, 10.67, 10.59, -16.30];
  return parseCfStatementText(pnls.map((pnl, i) => `1834251:${i} 28/09/2026 12:0${i}:00.000 Buy ${i === 6 ? "1.00" : "0.00"} COPPER 6.57 ${1000 + i} ${pnl.toFixed(2)} —`).join("\n"), "branden", "CF_Statement").trades.map((t, i) => ({ ...t, id: `copper-${i}`, executions: t.executions || [], groupId: "", groupRole: "none", hidden: false, createdAt: "2026-09-28T12:00:00Z", updatedAt: "2026-09-28T12:00:00Z" }));
}

test("seven copper settlements become one winning trade and undo restores exact sources", () => {
  const original = copper();
  const state = mergeTradeRecords(original, original.map(t => t.id), "branden", "merged");
  const visible = state.filter(t => !t.hidden);
  assert.equal(visible.length, 1);
  assert.equal(visible[0].pnl, 196.08);
  assert.equal(visible[0].status, "WIN");
  assert.equal(visible[0].executions.length, 7);
  assert.equal(visible[0].shares, 0);
  assert.equal(visible[0].avgEntry, 0);
  assert.equal(visible[0].returnPercent, 0);
  assert.deepEqual(undoTradeMerge(state, "merged", "branden"), original);
});

test("CF rebuild preserves merged membership by broker executions even when row IDs change", () => {
  const original = copper();
  const state = mergeTradeRecords(original, original.map(t => t.id), "branden", "merged");
  const parent = state.find(t => t.id === "merged")!;
  parent.notes = "Reviewed copper trade";
  const history = original.flatMap(t => t.executions.map(e => ({ ...e, source: t.symbol })));
  const rebuilt = buildCfTradesFromExecutionHistory(history, [], [], "branden", "CF_Statement").map((t, i) => ({ ...original[i], ...applyManualFieldsToCfStatementTrade(t, state), id: `rebuilt-${i}`, executions: t.executions || [], hidden: false, groupId: "", groupRole: "none" as const }));
  const once = reconcileTradeMerges([...rebuilt, parent]);
  const twice = reconcileTradeMerges(once);
  assert.equal(twice.filter(t => !t.hidden).length, 1);
  assert.equal(twice.find(t => t.id === "merged")?.pnl, 196.08);
  assert.equal(twice.find(t => t.id === "merged")?.notes, "Reviewed copper trade");
  assert.equal(twice.filter(t => t.groupRole === "child").length, 7);
  assert.equal(undoTradeMerge(twice, "merged", "branden").filter(t => !t.hidden).length, 7);
});

test("selection validation rejects foreign, hidden, incompatible, duplicate and nested merges", () => {
  const rows = copper();
  assert.throws(() => mergeTradeRecords(rows, [rows[0].id], "branden", "x"));
  assert.throws(() => mergeTradeRecords(rows, [rows[0].id, rows[0].id], "branden", "x"));
  assert.throws(() => mergeTradeRecords(rows, [rows[0].id, rows[1].id], "other-user", "x"));
  for (const change of [{ symbol: "OTHER" }, { side: "LONG" }, { portfolioTag: "Other" }, { hidden: true }, { groupRole: "child" }]) {
    const changed = rows.map((t, i) => i === 1 ? { ...t, ...change } as TradeLogEntry : t);
    assert.throws(() => mergeTradeRecords(changed, [rows[0].id, rows[1].id], "branden", "x"));
  }
});

test("known quantities retain weighted execution prices and review evidence", () => {
  const rows = copper().slice(0, 2).map((t, i) => ({ ...t, pnl: 10, shares: 1, customTags: [], notes: `note-${i}`, screenshots: [`shot-${i}`], executions: [
    { ...t.executions[0], id: `entry-${i}`, sourceKey: `entry-${i}`, type: "ENTRY" as const, shares: 1, price: 10 + i, pnl: 0, time: "09:00:00" },
    { ...t.executions[0], shares: 1, price: 20 + i, pnl: 10 }
  ] }));
  const merged = buildMergedTrade(rows, "merged");
  assert.equal(merged.avgEntry, 10.5);
  assert.equal(merged.exitPrice, 20.5);
  assert.equal(merged.shares, 2);
  assert.equal(merged.pnl, 20);
  assert.equal(merged.screenshots.length, 2);
  assert(merged.notes.includes("note-0") && merged.notes.includes("note-1"));
});

test("incomplete statement replacement cannot silently drop merged settlements", () => {
  const rows = copper();
  const state = mergeTradeRecords(rows, rows.map(t => t.id), "branden", "merged");
  assert.throws(() => reconcileTradeMerges(state.filter(t => t.id !== rows[0].id)), /omits executions/);
});

test("a rebuilt cycle overlapping two manual groups is rejected instead of double-counted", () => {
  const rows = copper();
  let state = mergeTradeRecords(rows, rows.slice(0, 2).map(t => t.id), "branden", "merge-one");
  state = mergeTradeRecords(state, rows.slice(2).map(t => t.id), "branden", "merge-two");
  const combinedRaw = { ...rows[0], executions: rows.flatMap(t => t.executions) };
  assert.throws(() => reconcileTradeMerges([...state.filter(t => t.groupRole === "parent"), combinedRaw]), /multiple merged/);
});

test("a broad CF reimport preserves pre-period manual merge fills and saves rebuilt open positions", () => {
  const owner = "branden";
  const portfolio = "CF_Statement";
  const current = parseCfStatementText([
    "01 Dec 2026 00:00 - 14 Dec 2026 17:00",
    "14/12/2026 10:01 Buy 55.00 XYZ 46.00 47.00 500.00 2585.00 44.00 50.00 55.00 0.10",
    "1:2 02/12/2026 10:00:00.000 Sell 0.20 GBP/USD 1.30 1002 -20.00 0.10",
    "1:3 04/12/2026 10:00:00.000 Buy 0.15 GBP/USD 1.30 1003 — 0.10",
    "1:4 10/12/2026 10:00:00.000 Sell 0.15 GBP/USD 1.29 1004 -10.00 0.10",
    "1:5 14/12/2026 10:01:00.000 Buy 50.00 XYZ 46.00 1005 — 0.10"
  ].join("\n"), owner, portfolio);
  const earlier = parseCfStatementText([
    "1:1 19/11/2026 10:00:00.000 Buy 0.20 GBP/USD 1.31 1001 — 0.10",
    "1:2 02/12/2026 10:00:00.000 Sell 0.20 GBP/USD 1.30 1002 -20.00 0.10"
  ].join("\n"), owner, portfolio);
  const toHistory = (trades: typeof current.trades) => trades.flatMap(t => (t.executions || []).map(e => ({ ...e, source: t.symbol })));
  const toStored = (t: typeof current.trades[number], id: string): TradeLogEntry => ({
    ...t, id, executions: t.executions || [], hidden: false, groupId: "", groupRole: "none",
    createdAt: "2026-12-14T12:00:00Z", updatedAt: "2026-12-14T12:00:00Z"
  });
  const parent = buildMergedTrade([toStored(earlier.trades[0], "old-child")], "reviewed-merge");
  parent.notes = "Keep my review";
  const oldHistory = toHistory(earlier.trades);
  const newHistory = toHistory(current.trades);
  const options = {
    statementStartDate: current.equityStatementStartDate,
    statementEndDate: current.equityStatementDate,
    currentStatementSymbols: current.transactions.map(t => t.symbol)
  };
  function rebuild(history: ReturnType<typeof toHistory>) {
    return buildCfTradesFromExecutionHistory(history, current.openPositions, current.workingOrders, owner, portfolio)
      .map((trade, i) => toStored(trade, `rebuilt-${i}`));
  }

  const originalReplay = mergeCfExecutionHistory(oldHistory, newHistory, options);
  assert.throws(() => reconcileTradeMerges([...rebuild(originalReplay), parent]), /omits executions from merged GBP/);
  const updatedReplay = mergeCfExecutionHistory(oldHistory, newHistory, {
    ...options,
    mergedTradeExecutions: toHistory([parent])
  });
  assert.equal(updatedReplay.filter(fill => fill.sourceKey === "cf-transaction:1:2").length, 1);
  const saved = reconcileTradeMerges([...rebuild(updatedReplay), parent]);
  const visible = saved.filter(t => !t.hidden);
  const positions = visible.filter(t => t.symbol === "XYZ");
  assert.deepEqual(positions.map(t => [t.status, t.shares, t.executions.length]), [["OPEN", 55, 1]]);
  const reviewed = visible.find(t => t.id === parent.id);
  assert.equal(reviewed?.notes, parent.notes);
  assert.equal(reviewed?.pnl, -20);
  assert.deepEqual(reviewed?.executions.map(e => e.sourceKey), parent.executions.map(e => e.sourceKey));
  assert.equal(visible.filter(t => t.symbol === "GBP/USD").length, 2);
});
