import assert from "node:assert/strict";
import test from "node:test";
import { buildCfTradesFromExecutionHistory, parseCfStatementText, type ParsedOpenPositionRow } from "../lib/cf-statement";
import { applyManualFieldsToCfStatementTrade } from "../lib/cf-import-reconciliation";
import { cfImportTradesEquivalent, mergeCfExecutionHistory, replaceActiveWorkingOrders, runAtomicCfImport, type CfWorkingOrderMetadata } from "../lib/cf-import-idempotency";
import type { TradeExecution, TradeLogEntry, TradeLogInput } from "../lib/types";

for (const [settledPnl, openingShares, matchedShares] of [[911.08, 0.27, 0.05], [-911.08, 0.27, 0.05], [0, 0.27, 0.05], [241.94, 0.72, 0.5]]) {
  test(`split closing transactions conserve broker P&L (${settledPnl}, ${matchedShares} matched) across repeated rebuilds`, () => {
    const parsed = parseCfStatementText([
      `1:1 02/01/2026 11:54:11.378 Sell ${openingShares} EUR/USD 1.17348 1001 — 0.27`,
      "1:2 02/01/2026 16:56:47.922 Buy 0.22 EUR/USD 1.17238 1002 122.32 0.22",
      `1:3 05/01/2026 09:43:25.602 Buy 1.00 EUR/USD 1.16786 1003 ${settledPnl} 1.00`
    ].join("\n"), "branden", "CF_Statement");
    let trades = parsed.trades;
    for (let replay = 0; replay < 20; replay += 1) {
      const exits = trades.flatMap((trade) => trade.executions || [])
        .filter((execution) => execution.sourceKey === "cf-transaction:1:3");
      assert.equal(exits.length, 2);
      assert(exits.every((execution) => execution.type === "EXIT"));
      assert(Math.abs(exits.reduce((sum, execution) => sum + execution.shares, 0) - 1) < 1e-9);
      assert(Math.abs(exits.reduce((sum, execution) => sum + execution.pnl, 0) - settledPnl) < 1e-8);
      assert(Math.abs(exits.find((execution) => execution.shares === matchedShares)!.pnl - settledPnl * matchedShares) < 1e-8);
      assert(Math.abs(trades.reduce((sum, trade) => sum + trade.pnl, 0) - (122.32 + settledPnl)) < 1e-8);
      assert(Math.abs(trades.reduce((sum, trade) => sum + trade.commission, 0) - 1.49) < 1e-8);
      trades = buildCfTradesFromExecutionHistory(
        [...trades, ...trades].flatMap((trade) => (trade.executions || []).map((execution) => ({ ...execution, source: trade.symbol }))),
        [], [], "branden", "CF_Statement"
      );
    }
  });
}

function importedTrade(): TradeLogEntry {
  return {
    id: "branden-lly", userId: "branden", importSource: "cf-statement-pdf", importRowKey: "lly-row", symbol: "LLY", side: "LONG", status: "OPEN",
    entryDate: "2026-07-15", exitDate: "", openTime: "10:00:00", closeTime: "", avgEntry: 1100, exitPrice: 0,
    stopPrice: 1079.96, takeProfitPrice: 1287.94, shares: 3, commission: 1.25, usedMargin: 3300, risk: 300,
    pnl: 25, rMultiple: 0.08, returnPercent: 0, daysInTrade: 2, setupTags: ["Breakout"], mistakeTags: [], customTags: ["CF Statement"],
    manualGrade: "A", portfolioTag: "CF_Statement", emotion: "", tradeQuality: "", checklistItems: [], notes: "Keep the linked bracket.",
    reviewSections: { setup: "Breakout", entry: "Waited for confirmation", exit: "", didRight: "Sized correctly", didWrong: "", general: "" },
    screenshots: ["chart.png"], chartLinks: ["https://example.test/lly"], executions: [
      { id: "entry", type: "ENTRY", date: "2026-07-15", time: "10:00:00", side: "LONG", shares: 3, price: 1100, pnl: 0, commission: 1.25, source: "broker", sourceKey: "entry" }
    ], hidden: false, groupId: "", groupRole: "none", createdAt: "2026-07-17T16:00:00Z", updatedAt: "2026-07-17T16:00:00Z"
  };
}

function llyOrders(): CfWorkingOrderMetadata[] {
  return [
    { orderId: "lly-early-stop", orderDate: "2026-07-17", timeValue: "10:00:00", direction: "Sell", shares: 1, symbol: "LLY", orderType: "STOP", orderPrice: 1132.94 },
    { orderId: "lly-bracket-stop", orderDate: "2026-07-17", timeValue: "10:00:01", direction: "Sell", shares: 3, symbol: "LLY", orderType: "STOP", orderPrice: 1079.96 },
    { orderId: "lly-profit-limit", orderDate: "2026-07-17", timeValue: "10:00:02", direction: "Sell", shares: 1, symbol: "LLY", orderType: "LIMIT", orderPrice: 1287.94 }
  ];
}

function froCfStatementTrade(): TradeLogInput {
  return {
    userId: "branden", importSource: "cf-statement-pdf", importRowKey: "cf-open-position:FRO|LONG|2026-09-01",
    symbol: "FRO", side: "LONG", status: "OPEN", entryDate: "2026-09-01", exitDate: "", openTime: "11:31",
    closeTime: "", avgEntry: 44.8885, exitPrice: 0, stopPrice: 43.73, takeProfitPrice: 50.28, shares: 100,
    commission: 0.71, usedMargin: 4542, risk: 0, pnl: 0, rMultiple: 0, returnPercent: 0, daysInTrade: 2,
    setupTags: [], mistakeTags: [], customTags: ["CF Statement", "Open Position"], manualGrade: "", portfolioTag: "CF_Statement",
    emotion: "", tradeQuality: "", checklistItems: [], notes: "", reviewSections: undefined, screenshots: [], chartLinks: [],
    executions: [
      { id: "fro-entry", type: "ENTRY", date: "2026-09-01", time: "11:31:37.015", side: "LONG", shares: 54, price: 44.37, pnl: 0, commission: 0.1, source: "FRO", sourceKey: "fro-entry" }
    ]
  };
}

function froManualReviewedTrade(): TradeLogEntry {
  return {
    id: "manual-fro", userId: "branden", importSource: "", importRowKey: "", symbol: "FRO", side: "LONG", status: "OPEN",
    entryDate: "2026-09-01", exitDate: "", openTime: "", closeTime: "", avgEntry: 44.89, exitPrice: 0, stopPrice: 43.73,
    takeProfitPrice: 50.28, shares: 100, commission: 0, usedMargin: 0, risk: 5, pnl: 0, rMultiple: 0, returnPercent: 0,
    daysInTrade: 2, setupTags: ["CANSLIM"], mistakeTags: [], customTags: ["Swing candidate"], manualGrade: "A",
    portfolioTag: "CF_Statement", emotion: "", tradeQuality: "", checklistItems: [], notes: "Reviewed FRO setup.",
    reviewSections: { setup: "Breakout setup", entry: "", exit: "", didRight: "", didWrong: "", general: "" },
    screenshots: [], chartLinks: [], executions: [], hidden: false, groupId: "", groupRole: "none",
    createdAt: "2026-09-01T16:00:00.000Z", updatedAt: "2026-09-01T16:00:00.000Z"
  };
}

test("CF open positions adopt the unique matching reviewed manual trade instead of creating a duplicate", () => {
  const rebuilt = froCfStatementTrade();
  const reviewedManual = froManualReviewedTrade();

  const reconciled = applyManualFieldsToCfStatementTrade(rebuilt, [reviewedManual]);

  assert.equal(reconciled.id, reviewedManual.id);
  assert.equal(reconciled.risk, 5);
  assert.deepEqual(reconciled.setupTags, ["CANSLIM"]);
  assert.equal(reconciled.manualGrade, "A");
  assert.equal(reconciled.notes, "Reviewed FRO setup.");
  assert.deepEqual(reconciled.reviewSections, reviewedManual.reviewSections);
  assert.deepEqual(reconciled.customTags, ["CF Statement", "Open Position", "Swing candidate"]);
  assert.equal(reconciled.importRowKey, rebuilt.importRowKey);
  assert.equal(reconciled.avgEntry, 44.8885);
  assert.equal(reconciled.shares, 100);
});

test("CF open-position adoption is skipped when multiple manual matches exist", () => {
  const rebuilt = froCfStatementTrade();
  const first = froManualReviewedTrade();
  const second = { ...froManualReviewedTrade(), id: "manual-fro-two", openTime: "" };

  const reconciled = applyManualFieldsToCfStatementTrade(rebuilt, [first, second]);

  assert.equal(reconciled.id, undefined);
  assert.equal(reconciled.risk, rebuilt.risk);
  assert.deepEqual(reconciled.setupTags, []);
  assert.equal(reconciled.manualGrade, "");
});

test("replaying the same July 17 import leaves broker trades and manual fields unchanged", () => {
  const original = importedTrade();
  const incoming = structuredClone(original) as TradeLogInput;
  const state = { trades: [] as TradeLogEntry[], orders: [] as CfWorkingOrderMetadata[], equity: 100_000, tradeWrites: 0 };

  const importStatement = () => {
    if (!cfImportTradesEquivalent(state.trades, [incoming])) {
      state.trades = [structuredClone(original)];
      state.tradeWrites += 1;
    }
    state.orders = replaceActiveWorkingOrders(llyOrders());
  };
  importStatement();
  const afterFirst = structuredClone(state);
  importStatement();

  assert.deepEqual(state.trades, afterFirst.trades);
  assert.equal(state.tradeWrites, 1);
  assert.equal(state.trades.length, 1);
  assert.deepEqual(state.trades[0].executions, original.executions);
  assert.equal(state.trades[0].commission, original.commission);
  assert.equal(state.trades[0].pnl, original.pnl);
  assert.equal(state.trades[0].shares, original.shares);
  assert.equal(state.trades[0].notes, original.notes);
  assert.deepEqual(state.trades[0].reviewSections, original.reviewSections);
  assert.equal(state.trades[0].manualGrade, original.manualGrade);
  assert.deepEqual(state.trades[0].setupTags, original.setupTags);
  assert.equal(state.trades[0].stopPrice, original.stopPrice);
  assert.equal(state.trades[0].risk, original.risk);
  assert.equal(state.equity, afterFirst.equity);
  assert.deepEqual(state.orders, afterFirst.orders);
});

test("the CF execution-history rebuild is idempotent for executions, commissions, P&L, and open quantity", () => {
  const entry = { ...importedTrade().executions[0], source: "LLY" };
  const openPositions: ParsedOpenPositionRow[] = [{
    entryDate: "2026-07-15", timeValue: "10:00:00", side: "LONG", shares: 3, symbol: "LLY", entryPrice: 1100,
    currentPrice: 1179.11, usedMargin: 3300, stopPrice: 1079.96, takeProfitPrice: 1287.94, floatingPnl: 237.33, commission: 1.25
  }];
  const first = buildCfTradesFromExecutionHistory([entry], openPositions, llyOrders(), "branden", "CF_Statement");
  const replayHistory = [...first, ...first].flatMap((trade) => (trade.executions || []).map((execution) => ({ ...execution, source: trade.symbol })));
  const second = buildCfTradesFromExecutionHistory(replayHistory, openPositions, llyOrders(), "branden", "CF_Statement");
  assert.equal(first.length, 1);
  assert.equal(second.length, 1);
  assert.deepEqual(second[0].executions, first[0].executions);
  assert.equal(second[0].commission, first[0].commission);
  assert.equal(second[0].pnl, first[0].pnl);
  assert.equal(second[0].shares, first[0].shares);
  assert.equal(second[0].stopPrice, first[0].stopPrice);
  assert.equal(second[0].takeProfitPrice, first[0].takeProfitPrice);
});

test("the current statement replaces matching transaction IDs instead of accumulating P&L on every replay", () => {
  const currentDxcm = {
    ...importedTrade().executions[0], id: "dxcm-current", type: "EXIT" as const, side: "LONG" as const,
    sourceKey: "cf-transaction:dxcm-close", source: "DXCM", shares: 10, price: 74, pnl: -3, commission: 1
  };
  const previouslyAccumulated = { ...currentDxcm, id: "dxcm-stored", pnl: -6, commission: 2 };
  const olderTransaction = { ...currentDxcm, id: "older", sourceKey: "cf-transaction:older-close", pnl: -119.4 };
  const once = mergeCfExecutionHistory([olderTransaction, previouslyAccumulated], [currentDxcm]);
  const twice = mergeCfExecutionHistory(once, [currentDxcm]);
  const threeTimes = mergeCfExecutionHistory(twice, [currentDxcm]);
  assert.equal(once.length, 2);
  assert.equal(once.find((execution) => execution.sourceKey === currentDxcm.sourceKey)?.pnl, -3);
  assert.equal(once.find((execution) => execution.sourceKey === currentDxcm.sourceKey)?.commission, 1);
  assert.deepEqual(twice, once);
  assert.deepEqual(threeTimes, once);
  assert.equal(threeTimes.reduce((sum, execution) => sum + execution.pnl, 0), -122.4);
});

test("broad CF statement replay replaces stale prior broker history for symbols closed by statement end", () => {
  const staleJanuaryEntry: TradeExecution = {
    id: "jan-entry", type: "ENTRY", date: "2026-01-26", time: "13:01:00", side: "LONG",
    shares: 17, price: 28656.39, pnl: 0, commission: 0, source: ".US100", sourceKey: "cf-transaction:jan-entry"
  };
  const currentExitOnly: TradeExecution = {
    id: "sep-exit", type: "EXIT", date: "2026-09-01", time: "14:42:52", side: "LONG",
    shares: 0.2, price: 28983.05, pnl: 0, commission: 0, source: ".US100", sourceKey: "cf-transaction:sep-exit"
  };

  const merged = mergeCfExecutionHistory([staleJanuaryEntry], [currentExitOnly], {
    statementStartDate: "2026-07-01",
    statementEndDate: "2026-09-01",
    currentStatementSymbols: [".US100"],
    currentOpenSymbols: []
  });

  assert.deepEqual(merged, [currentExitOnly]);
});

test("broad CF statement replay replaces stale prior broker history even when symbol remains open", () => {
  const staleJanuaryEntry: TradeExecution = {
    id: "jan-entry", type: "ENTRY", date: "2026-01-26", time: "13:01:00", side: "LONG",
    shares: 17, price: 28656.39, pnl: 0, commission: 0, source: ".US100", sourceKey: "cf-transaction:jan-entry"
  };
  const currentShortEntry: TradeExecution = {
    id: "sep-short", type: "ENTRY", date: "2026-09-01", time: "14:42:52", side: "SHORT",
    shares: 0.2, price: 28983.05, pnl: 0, commission: 0, source: ".US100", sourceKey: "cf-transaction:sep-short"
  };

  const merged = mergeCfExecutionHistory([staleJanuaryEntry], [currentShortEntry], {
    statementStartDate: "2026-07-01",
    statementEndDate: "2026-09-01",
    currentStatementSymbols: [".US100"],
    currentOpenSymbols: [".US100"]
  });

  assert.deepEqual(merged, [currentShortEntry]);
});

test("narrow CF statement import keeps prior broker history for same-symbol carryover matching", () => {
  const priorEntry: TradeExecution = {
    id: "prior-entry", type: "ENTRY", date: "2026-08-29", time: "18:05:00", side: "LONG",
    shares: 0.8, price: 29000, pnl: 0, commission: 0, source: ".US100", sourceKey: "cf-transaction:prior-entry"
  };
  const currentExit: TradeExecution = {
    id: "current-exit", type: "EXIT", date: "2026-09-01", time: "14:42:52", side: "LONG",
    shares: 0.8, price: 28983.05, pnl: -13.56, commission: 0, source: ".US100", sourceKey: "cf-transaction:current-exit"
  };

  const merged = mergeCfExecutionHistory([priorEntry], [currentExit], {
    statementStartDate: "2026-09-01",
    statementEndDate: "2026-09-01",
    currentStatementSymbols: [".US100"],
    currentOpenSymbols: []
  });

  assert.deepEqual(merged, [priorEntry, currentExit]);
});

test("working orders replace by current statement state without duplicates or stale removed orders", () => {
  const duplicated = replaceActiveWorkingOrders([...llyOrders(), { ...llyOrders()[0] }]);
  assert.equal(duplicated.length, 3);
  const changed = replaceActiveWorkingOrders([
    { ...llyOrders()[1], orderPrice: 1085 },
    llyOrders()[2]
  ]);
  assert.equal(changed.length, 2);
  assert.equal(changed.find((order) => order.orderId === "lly-bracket-stop")?.orderPrice, 1085);
  assert(!changed.some((order) => order.orderId === "lly-early-stop"));
});

test("a working-order persistence failure rolls back the entire import transaction", async () => {
  const durable = { trades: [importedTrade()], orders: llyOrders() };
  let pending = structuredClone(durable);
  const transaction = {
    begin: async () => { pending = structuredClone(durable); },
    commit: async () => { durable.trades = pending.trades; durable.orders = pending.orders; },
    rollback: async () => { pending = structuredClone(durable); }
  };
  await assert.rejects(runAtomicCfImport(transaction, async () => {
    pending.trades = [{ ...importedTrade(), shares: 2 }];
    throw new Error("working-order metadata write failed");
  }), /metadata write failed/);
  assert.equal(durable.trades[0].shares, 3);
  assert.deepEqual(durable.orders, llyOrders());
});

test("statement coverage uses the period end instead of an older working-order date", () => {
  const parsed = parseCfStatementText([
    "21/07/2026 09:31 12659050 Sell 2.00 LLY STOP 1,130.22 1,164.09 GTC — —",
    "Created 22/07/2026 17:14 GMT-4",
    "21 Jul 2026 18:00 — 22 Jul 2026 17:14",
    "1659201:391119 22/07/2026 09:30:05.065 Sell 50.00 RELY 23.50 14070296 -67.00 0.35"
  ].join("\n"), "branden", "CF_Statement");

  assert.equal(parsed.equityStatementDate, "2026-07-22");
});

test("statement coverage falls back to the labeled Created date", () => {
  const parsed = parseCfStatementText([
    "21/07/2026 09:31 12659050 Sell 2.00 LLY STOP 1,130.22 1,164.09 GTC — —",
    "Created 22/07/2026 17:14 GMT-4"
  ].join("\n"), "branden", "CF_Statement");

  assert.equal(parsed.equityStatementDate, "2026-07-22");
});

test("statement coverage handles a period ending in a new month", () => {
  const parsed = parseCfStatementText(
    "31 Jul 2026 18:00 - 01 Aug 2026 17:14",
    "branden",
    "CF_Statement"
  );

  assert.equal(parsed.equityStatementDate, "2026-08-01");
});

test("statement coverage does not guess from transaction or working-order dates", () => {
  const parsed = parseCfStatementText([
    "21/07/2026 09:31 12659050 Sell 2.00 LLY STOP 1,130.22 1,164.09 GTC — —",
    "1659201:391119 22/07/2026 09:30:05.065 Sell 50.00 RELY 23.50 14070296 -67.00 0.35"
  ].join("\n"), "branden", "CF_Statement");

  assert.equal(parsed.equityStatementDate, "");
});

test("open-position parser handles glued CF statement numeric columns", () => {
  const parsed = parseCfStatementText(
    "01/09/2026 13:25 Sell 0.80 .US100 29,046.00 29,086.60 2,326.87 ‑23,269.2829,218.40 28,771.49 ‑32.48 0.00 —",
    "branden",
    "CF_Statement"
  );

  assert.equal(parsed.openPositions.length, 1);
  assert.deepEqual(parsed.openPositions[0], {
    entryDate: "2026-09-01",
    timeValue: "13:25",
    side: "SHORT",
    shares: 0.8,
    symbol: ".US100",
    entryPrice: 29046,
    currentPrice: 29086.6,
    usedMargin: 2326.87,
    stopPrice: 29218.4,
    takeProfitPrice: 28771.49,
    floatingPnl: -32.48,
    commission: 0
  });
});

test("current futures shorts from open positions do not merge into old long cycles", () => {
  const parsed = parseCfStatementText([
    "01 Jul 2026 00:00 - 01 Sep 2026 17:14",
    "01/09/2026 13:25 Sell 0.80 .US100 29,046.00 29,086.60 2,326.87 ‑23,269.2829,218.40 28,771.49 ‑32.48 0.00 —",
    "1659201:708018 21/08/2026 14:30:44.808 Buy 1.30 .US100 29278.35 1001 — 0.00",
    "1659151:485827 21/08/2026 14:49:02.370 Buy 0.10 .US100 29297.65 1002 — 0.00",
    "1659151:485885 21/08/2026 14:54:09.703 Buy 0.10 .US100 29312.15 1003 — 0.00",
    "1659201:708224 21/08/2026 14:57:31.698 Buy 0.10 .US100 29316.15 1004 — 0.00",
    "1659151:486004 21/08/2026 15:08:02.102 Buy 0.10 .US100 29322.45 1005 — 0.00",
    "1659201:708360 21/08/2026 15:11:44.499 Sell 1.70 .US100 29307.75 1006 36.48 0.00",
    "1834251:35568 26/08/2026 14:44:52.599 Buy 1.70 .US100 29227.75 2001 — 0.00",
    "1834251:35574 26/08/2026 14:45:05.498 Buy 1.30 .US100 29229.05 2002 — 0.00",
    "1834251:35587 26/08/2026 14:45:31.496 Buy 0.30 .US100 29241.75 2003 — 0.00",
    "1834251:35604 26/08/2026 14:47:03.908 Buy 0.10 .US100 29253.05 2004 — 0.00",
    "1834251:35801 26/08/2026 15:01:51.633 Buy 0.10 .US100 29269.05 2005 — 0.00",
    "1834251:37029 26/08/2026 15:49:08.528 Buy 0.10 .US100 29266.25 2006 — 0.00",
    "1834251:37050 26/08/2026 15:53:47.303 Sell 3.60 .US100 29230.55 2007 -6.32 0.00",
    "1834201:19764 26/08/2026 15:56:10.592 Buy 2.00 .US100 29237.15 2008 — 0.00",
    "1834251:37068 26/08/2026 15:57:27.209 Sell 2.00 .US100 29238.45 2009 2.60 0.00",
    "1834251:37099 26/08/2026 16:00:26.204 Buy 3.00 .US100 29222.80 2010 — 0.00",
    "1834251:37103 26/08/2026 16:00:32.065 Sell 3.00 .US100 29226.90 2011 12.30 0.00",
    "1834251:85285 01/09/2026 13:25:46.769 Sell 0.50 .US100 29074.85 3001 — 0.00",
    "1834201:49171 01/09/2026 14:33:59.034 Sell 0.10 .US100 29027.65 3002 — 0.00",
    "1834251:85932 01/09/2026 14:42:52.360 Sell 0.20 .US100 28983.05 3003 — 0.00"
  ].join("\n"), "branden", "CF_Statement");

  const us100Trades = parsed.trades.filter((trade) => trade.symbol === ".US100");
  const augustTwentyFirst = us100Trades.find((trade) => trade.entryDate === "2026-08-21");
  const septemberFirstShort = us100Trades.find((trade) => trade.entryDate === "2026-09-01" && trade.side === "SHORT");

  assert(augustTwentyFirst);
  assert.equal(augustTwentyFirst.exitDate, "2026-08-21");
  assert.equal(augustTwentyFirst.shares, 1.7);
  assert(!us100Trades.some((trade) => trade.entryDate < "2026-08-21"));
  assert(septemberFirstShort);
  assert.equal(septemberFirstShort.status, "OPEN");
  assert.equal(septemberFirstShort.shares, 0.8);
  assert(Math.abs(septemberFirstShort.avgEntry - 29046) < 0.000001);
  assert.equal(septemberFirstShort.stopPrice, 29218.4);
  assert.equal(septemberFirstShort.takeProfitPrice, 28771.49);
  assert.deepEqual(
    septemberFirstShort.executions?.map((execution) => execution.shares),
    [0.5, 0.1, 0.2]
  );
});

test("settled unmatched closing rows do not become fake open reverse positions", () => {
  const parsed = parseCfStatementText([
    "01 Jan 2026 00:00 - 01 Sep 2026 17:14",
    "1156051:223168 14/01/2026 16:05:28.734 Sell 11.00 UPS 107.19 7381829 81.62 0.08",
    "1156051:236428 15/01/2026 11:03:56.279 Buy 19.00 UPS 108.05 7420840 — 0.13"
  ].join("\n"), "branden", "CF_Statement");

  const upsTrades = parsed.trades.filter((trade) => trade.symbol === "UPS");
  assert.equal(upsTrades.filter((trade) => trade.status === "OPEN").length, 0);
  assert(upsTrades.some((trade) => trade.customTags.includes("Needs review") && trade.status !== "OPEN"));
});

test("carryover exits without a documented entry do not invent a return percentage", () => {
  const parsed = parseCfStatementText([
    "31 Dec 2025 00:00 - 22 Sep 2026 17:14",
    "16/09/2026 05:00 Sell 1.00 COPPER 6.6655 6.5176 100.00 — — — -180.30 0.00 —",
    "1834251:235877 17/09/2026 05:12:19.606 Buy 1.00 COPPER 6.5176 1001 -180.30 0.00"
  ].join("\n"), "branden", "CF_Statement");

  const copper = parsed.trades.find((trade) => trade.symbol === "COPPER");
  assert(copper);
  assert(copper.customTags.includes("Needs review"));
  assert.equal(copper.returnPercent, 0);
});

test("rounded-zero copper settlements preserve broker P&L through import and replay", () => {
  const parsed = parseCfStatementText([
    "26 Sep 2026 18:00 - 28 Sep 2026 17:51",
    "1834251:322742 28/09/2026 06:52:44.945 Buy 0.00 COPPER 6.5743 15466617 46.21 —",
    "1834251:322760 28/09/2026 07:00:08.250 Buy 0.00 COPPER 6.5753 15466620 76.58 —",
    "1834251:324137 28/09/2026 09:47:52.739 Buy 0.00 COPPER 6.5716 15469711 59.57 —",
    "1834251:324627 28/09/2026 10:10:27.945 Sell 0.00 COPPER 6.5570 15471085 — —",
    "1834251:326202 28/09/2026 11:37:41.179 Buy 0.00 COPPER 6.5693 15474391 8.76 —",
    "1834251:326207 28/09/2026 11:37:46.242 Buy 0.00 COPPER 6.5693 15474397 10.67 —",
    "1834251:326212 28/09/2026 11:37:51.002 Buy 0.00 COPPER 6.5693 15474453 10.59 —",
    "1834251:326562 28/09/2026 12:11:59.588 Sell 0.00 COPPER 6.5486 15475349 — —",
    "1834251:326566 28/09/2026 12:12:10.222 Sell 0.00 COPPER 6.5504 15475354 — —",
    "1834251:326577 28/09/2026 12:12:16.542 Sell 0.00 COPPER 6.5504 15475367 — —",
    "1834251:326832 28/09/2026 12:26:51.326 Buy 1.00 COPPER 6.5913 15291840 -16.30 —"
  ].join("\n"), "branden", "CF_Statement");
  const history = (trades: TradeLogInput[]) => trades.flatMap(trade =>
    (trade.executions || []).map(execution => ({ ...execution, source: trade.symbol })));
  const current = history(parsed.trades);
  const first = buildCfTradesFromExecutionHistory(current, [], [], "branden", "CF_Statement");
  const replay = buildCfTradesFromExecutionHistory(mergeCfExecutionHistory(history(first), current), [], [], "branden", "CF_Statement");
  assert.equal(first.length, 7);
  assert.equal(Math.round(first.reduce((sum, trade) => sum + trade.pnl, 0) * 100), 19608);
  assert.equal(first.filter(trade => trade.status === "WIN").length, 6);
  assert.equal(first.filter(trade => trade.status === "OPEN").length, 0);
  for (const trade of first.filter(trade => trade.shares === 0)) {
    assert(trade.customTags.includes("Needs review"));
    assert(trade.customTags.includes("Quantity unavailable"));
    assert.equal(trade.executions?.length, 1);
    assert.equal(trade.executions?.[0].type, "EXIT");
    assert.equal(trade.exitPrice, trade.executions?.[0].price);
  }
  assert.deepEqual(replay, first);
});

test("zero-size settlements retain losses, breakeven and fees without consuming known lots", () => {
  const executions: TradeExecution[] = [
    { id: "entry", sourceKey: "cf-transaction:entry", type: "ENTRY", date: "2026-09-28", time: "09:00:00", side: "LONG", shares: 2, price: 10, pnl: 0, commission: 0, source: "TEST" },
    { id: "loss", sourceKey: "cf-transaction:loss", type: "EXIT", date: "2026-09-28", time: "10:00:00", side: "LONG", shares: 0, price: 9, pnl: -12, commission: 0.5, source: "TEST" },
    { id: "flat", sourceKey: "cf-transaction:flat", type: "EXIT", date: "2026-09-28", time: "11:00:00", side: "LONG", shares: 0, price: 10, pnl: 0, commission: 0.25, source: "TEST" }
  ];
  const trades = buildCfTradesFromExecutionHistory(executions, [], [], "branden", "CF_Statement");
  assert.equal(trades.find(trade => trade.status === "OPEN")?.shares, 2);
  const settlements = trades.filter(trade => trade.shares === 0);
  assert.equal(settlements.length, 2);
  assert.equal(settlements.reduce((sum, trade) => sum + trade.pnl, 0), -12);
  assert.equal(settlements.reduce((sum, trade) => sum + trade.commission, 0), 0.75);
});

test("open CF positions group carryover with recorded fills and retain reviews on reimport", () => {
  const { executions: [sample], ...reviewed } = importedTrade();
  for (const [symbol, positionShares, fillSizes] of [
    ["BAC", 55, [38, 2, 2, 3, 5]],
    ["BBIO", 25, [3]]
  ] as const) {
    const fills: TradeExecution[] = fillSizes.map((shares, index) => ({
      ...sample, id: `fill-${index}`, sourceKey: `cf-transaction:fill-${index}`,
      source: symbol, shares, price: 100 + index, commission: 0.1, time: `10:00:0${index}`
    }));
    const [first] = fills;
    const snapshot: ParsedOpenPositionRow = {
      entryDate: first.date, timeValue: first.time, side: "LONG", shares: positionShares,
      symbol, entryPrice: 101, currentPrice: 105, stopPrice: 95, takeProfitPrice: 115,
      usedMargin: 250, floatingPnl: 0, commission: 0
    };
    const [trade, ...extraTrades] = buildCfTradesFromExecutionHistory(fills, [snapshot], [], "branden", "CF_Statement");
    assert.equal(extraTrades.length, 0);
    assert.equal(trade.status, "OPEN");
    assert.equal(trade.shares, positionShares);
    assert.equal(trade.avgEntry, snapshot.entryPrice);
    assert.equal(trade.stopPrice, snapshot.stopPrice);
    assert.equal(trade.usedMargin, snapshot.usedMargin);
    assert.equal(trade.importRowKey, `cf-cycle:${symbol}:LONG:${first.date}:fill-0`);
    assert.deepEqual(trade.executions?.map(fill => fill.sourceKey), fills.map(fill => fill.sourceKey));
    assert.equal(trade.commission, fills.reduce((total, fill) => total + fill.commission, 0));
    assert(trade.customTags.includes("Incomplete fill history"));

    const oldCycle: TradeLogEntry = { ...reviewed, ...trade, executions: trade.executions || [],
      id: `${symbol}-recorded`, risk: 80, notes: "Recorded shares review", screenshots: ["recorded.png"] };
    const oldCarryover: TradeLogEntry = { ...oldCycle, id: `${symbol}-carryover`,
      importRowKey: `cf-baseline:${symbol}:LONG:${first.date}`,
      shares: positionShares - fillSizes.reduce<number>((sum, size) => sum + size, 0),
      executions: [], notes: "Carryover shares review", screenshots: ["carryover.png"] };
    const reconciled = applyManualFieldsToCfStatementTrade(trade, [oldCarryover, oldCycle]);
    assert.equal(reconciled.risk, 80);
    assert.equal(reconciled.notes, "Recorded shares review\n\nCarryover shares review");
    assert.deepEqual(reconciled.screenshots, ["recorded.png", "carryover.png"]);
    assert.equal(reconciled.importRowKey, oldCycle.importRowKey);

    const replay = (trade.executions || []).map(fill => ({ ...fill, source: symbol }));
    assert.deepEqual(buildCfTradesFromExecutionHistory([...replay, ...replay], [snapshot], [], "branden", "CF_Statement"), [trade]);
  }
});

test("a CF position closed to zero stays separate from a later position in the same ticker", () => {
  const parsed = parseCfStatementText([
    "01 Dec 2026 00:00 - 14 Dec 2026 17:00",
    "14/12/2026 10:04 Buy 3.00 XYZ 102.00 104.00 300.00 306.00 95.00 115.00 6.00 0.10",
    "1:1 14/12/2026 10:00:00.000 Buy 2.00 XYZ 100.00 1001 — 0.10",
    "1:2 14/12/2026 10:02:00.000 Sell 7.00 XYZ 101.00 1002 7.00 0.10",
    "1:3 14/12/2026 10:04:00.000 Buy 3.00 XYZ 102.00 1003 — 0.10"
  ].join("\n"), "branden", "CF_Statement");
  assert.equal(parsed.trades.length, 2);
  const closed = parsed.trades.find(trade => trade.status === "WIN");
  const open = parsed.trades.find(trade => trade.status === "OPEN");
  assert.equal(closed?.shares, 7);
  assert.equal(closed?.pnl, 7);
  assert.equal(closed?.returnPercent, 0);
  assert.equal(open?.shares, 3);
  assert.equal(open?.executions?.length, 1);
  assert.equal(open?.customTags.includes("Incomplete fill history"), false);
});
