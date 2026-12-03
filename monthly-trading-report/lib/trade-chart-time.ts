import type { Time, UTCTimestamp } from "lightweight-charts";

/** Lightweight Charts accepts date-only strings, but intraday times must be Unix seconds. */
export function tradeChartTime(value: string): Time {
  const timestamp = Date.parse(value);
  if (!Number.isFinite(timestamp)) throw new Error("The chart received an invalid candle timestamp.");
  if (/^\d{4}-\d{2}-\d{2}$/.test(value)) {
    if (new Date(timestamp).toISOString().slice(0, 10) !== value) {
      throw new Error("The chart received an invalid candle date.");
    }
    return value;
  }
  // Require an explicit timezone so the browser's local timezone cannot move bars.
  if (!/^\d{4}-\d{2}-\d{2}T.*(?:Z|[+-]\d{2}:\d{2})$/.test(value)) {
    throw new Error("The chart received a candle timestamp without a timezone.");
  }
  return Math.floor(timestamp / 1000) as UTCTimestamp;
}

function candleDay(value: Time) {
  if (typeof value === "number") return new Date(value * 1000).toISOString().slice(0, 10);
  if (typeof value === "string") return value;
  return `${value.year}-${String(value.month).padStart(2, "0")}-${String(value.day).padStart(2, "0")}`;
}

/** Return the original chart time so markers and candles always use the same time type. */
export function nearestTradeCandleTime(targetDate: string, candleTimes: Time[]): Time | null {
  if (!targetDate || !candleTimes.length) return null;
  return candleTimes.find(time => candleDay(time) === targetDate)
    ?? candleTimes.find(time => candleDay(time) > targetDate)
    ?? [...candleTimes].reverse().find(time => candleDay(time) < targetDate)
    ?? null;
}
