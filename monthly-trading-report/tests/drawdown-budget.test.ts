import assert from "node:assert/strict";
import test from "node:test";
import type { BrokerRow } from "../lib/broker-exposure";
import { defaultDrawdownBudget } from "../lib/drawdown-budget";

const now = Date.parse("2026-12-17T12:00:00Z");
const metadata = { IRA: { currentEquity: 20000 } };
const history = [
  { portfolioTag: "Trading", date: "2026-12-16", equity: 8500 },
  { portfolioTag: "Trading", date: "2026-12-01", equity: 8000 }
];

function tradingEquity(equity: number, asOf: string): BrokerRow {
  return {
    portfolio: "Trading", authorization: "", lastSync: null, failure: null, review: null, pnl: 0,
    snapshot: { equity, cash: null, buyingPower: null, invested: null, asOf, positionsAsOf: null, differences: [] }
  };
}

test("selected portfolio budget uses fresh equity and rounds to cents", () => {
  const live = tradingEquity(218.94, "2026-12-17T11:00:00Z");
  assert.equal(defaultDrawdownBudget("Trading", ["Trading", "IRA"], [live], metadata, history, now), 21.89);
});

test("all portfolios combines fresh and recorded equity only when every portfolio is known", () => {
  const live = tradingEquity(10000, "2026-12-17T11:00:00Z");
  assert.equal(defaultDrawdownBudget("", ["Trading", "IRA"], [live], metadata, history, now), 3000);
  assert.equal(defaultDrawdownBudget("", ["Trading", "IRA", "Unknown"], [live], metadata, history, now), undefined);
});

test("stale brokerage equity falls back to the latest recorded snapshot", () => {
  const stale = tradingEquity(10000, "2026-12-15T11:00:00Z");
  assert.equal(defaultDrawdownBudget("Trading", [], [stale], {}, history, now), 850);
});
