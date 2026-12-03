import assert from "node:assert/strict";
import test from "node:test";
import { nearestTradeCandleTime, tradeChartTime } from "../lib/trade-chart-time";

test("intraday chart times use Unix seconds and retain distinct hourly bars", () => {
  const times = ["2026-09-01T13:30:00Z", "2026-09-01T14:30:00Z", "2026-09-01T15:30:00Z"].map(tradeChartTime);
  assert.deepEqual(times, [1788269400, 1788273000, 1788276600]);
  assert.equal(new Set(times).size, 3);
  assert.equal(tradeChartTime("2026-09-01T09:30:00-04:00"), times[0]);
  assert.equal(nearestTradeCandleTime("2026-09-01", times), times[0]);
});

test("daily, weekly and monthly date strings remain business days", () => {
  assert.equal(tradeChartTime("2026-09-01"), "2026-09-01");
  assert.equal(tradeChartTime("2026-09-07"), "2026-09-07");
  assert.equal(tradeChartTime("2026-10-01"), "2026-10-01");
});

test("trade markers use the same chart time representation and nearest available day", () => {
  const daily = ["2026-09-01", "2026-09-03"].map(tradeChartTime);
  const intraday = ["2026-09-01T13:30:00Z", "2026-09-03T13:30:00Z"].map(tradeChartTime);
  for (const times of [daily, intraday]) {
    assert.equal(nearestTradeCandleTime("2026-09-01", times), times[0]);
    assert.equal(nearestTradeCandleTime("2026-09-02", times), times[1]);
    assert.equal(nearestTradeCandleTime("2026-09-10", times), times[1]);
    assert.equal(nearestTradeCandleTime("", times), null);
    assert.equal(nearestTradeCandleTime("2026-09-01", []), null);
  }
});

test("invalid dates and ambiguous timezone-free timestamps fail explicitly", () => {
  for (const value of ["not-a-date", "2026-02-30", "2026-09-01T13:30:00", "2026-09-01 13:30:00"]) {
    assert.throws(() => tradeChartTime(value), /invalid candle|without a timezone/);
  }
});
