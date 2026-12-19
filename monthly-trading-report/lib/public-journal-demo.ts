import sample from "@/app/demo/sample.json";
import { activityId, proposals } from "./snaptrade-apply";
import { positionUpdates } from "./snaptrade-position";
import { compare, type Activity, type Journal } from "./snaptrade-preview";
import { calculateGauge, type Candle } from "./market-gauge";
import { calculateTradeExcursion } from "./trade-excursion";
import { buildTradeMarketContext, type MarketArchive } from "./trade-market-context";
import type { MarketTimeframe } from "./market-data";
import type { TradeExecution, TradeLogEntry } from "./types";

const marketDate = "2026-12-11";
const marketClose = new Date(marketDate + "T22:00:00Z");
const priceHistoryStart = "2025-10-01";
const firstPriceDay = Date.parse(priceHistoryStart) / 86400000;

function seededUnit(seed: number) {
  let value = Math.imul(seed ^ (seed >>> 16), 0x45d9f3b);
  value = Math.imul(value ^ (value >>> 16), 0x45d9f3b);
  return ((value ^ (value >>> 16)) >>> 0) / 4294967296;
}

function symbolSeed(symbol: string) {
  return [...symbol].reduce((hash, char) => Math.imul(hash, 31) + char.charCodeAt(0), 0) | 0;
}

function priceWalk(symbol: string, dailyVolatility: number) {
  const end = Math.floor(marketClose.getTime() / 86400000);
  const values = new Map<number, number>();
  const seed = symbolSeed(symbol);
  let cumulative = 0;
  for (let day = firstPriceDay; day <= end; day += 1) {
    const weekSeed = Math.floor(day / 7) + seed;
    const monthSeed = Math.floor(day / 31) + seed;
    const drift = (seededUnit(monthSeed) - 0.44) * dailyVolatility * 0.65;
    const volatility = dailyVolatility * (0.5 + seededUnit(weekSeed * 211));
    const surprise = seededUnit(seed + day * 97) + seededUnit(seed + day * 127) - 1;
    cumulative += drift + volatility * surprise;
    values.set(day, cumulative);
  }
  return (day: number) => values.get(day) ?? 0;
}

const marketBases = {
  SPY: 645, QQQ: 570, IWM: 230, NVDA: 180, MSFT: 480, META: 620, AMZN: 225,
  GOOGL: 285, AVGO: 345, TSLA: 420, AMD: 220, PLTR: 170, CRWD: 460, COIN: 265, APP: 670
};
const marketSeries: Record<string, Candle[]> = Object.fromEntries(Object.entries(marketBases).map(([symbol, base]) => {
  const candles: Candle[] = [];
  const walk = priceWalk(symbol, 0.019);
  for (let day = new Date(priceHistoryStart + "T00:00:00Z"); day <= marketClose; day.setUTCDate(day.getUTCDate() + 1)) {
    if (day.getUTCDay() === 0 || day.getUTCDay() === 6) continue;
    const time = day.toISOString().slice(0, 10);
    const close = Number((base * Math.exp(walk(day.getTime() / 86400000))).toFixed(2));
    const open = candles.at(-1)?.close ?? close;
    candles.push({ time, open, close, high: Math.max(open, close) * 1.003, low: Math.min(open, close) * 0.997 });
  }
  return [symbol, candles];
}));

export function demoGauge(session = marketDate) {
  const gauge = calculateGauge(marketSeries, session);
  return gauge && { ...gauge, generated_at: marketClose.toISOString(), providers: ["Simulated"] };
}

let marketArchive: MarketArchive | undefined;

export function demoMarketContext(trade: TradeLogEntry) {
  if (!marketArchive) {
    const sessions = marketSeries.SPY.map(bar => bar.time).filter(session => session >= "2026-08-01");
    marketArchive = {
      sessions, refreshedAt: marketClose.toISOString(),
      snapshots: sessions.flatMap(session => {
        const gauge = demoGauge(session);
        return gauge ? [{ session, gauge, recordedAt: session + "T22:00:00Z",
          version: gauge.schema_version, source: "Reconstructed" as const }] : [];
      })
    };
  }
  return buildTradeMarketContext(trade, marketArchive, marketClose);
}

export function demoExcursion(trade: TradeLogEntry, stage: Stage) {
  const asOf = trade.exitDate || marketDate;
  const days = demoCandles(trade.symbol, stage).filter(bar => bar.time >= trade.entryDate && bar.time <= asOf);
  const bars = days.flatMap(day => ["09:35", "11:00", "13:00", "15:50"].map((time, index) => {
    const close = day.open + (day.close - day.open) * (index + 1) / 4;
    return { time: day.time + "T" + time + ":00", open: close, close, high: close * 1.006, low: close * 0.994 };
  }));
  return calculateTradeExcursion(trade, bars, { asOf, provider: "Simulated", interval: "Sample bars" });
}

const demoKey = "public-simulated-account";
export const demoPortfolio = "SnapTrade Demo";
export const demoCookie = "journal_demo_stage";
export const stages = ["open", "trim", "closed"] as const;
export type Stage = typeof stages[number];

export function demoStage(value?: string): Stage {
  return value === "trim" || value === "closed" ? value : "open";
}

const initialTrade = sample.trades[0] as TradeLogEntry;
const demoFills: Activity[] = [
  { date: "2026-12-09", type: "BUY", units: "10", price: "100", fee: "0", transaction_id: "demo-entry" },
  { date: "2026-12-10", type: "SELL", units: "4", price: "110", fee: "0", transaction_id: "demo-trim" },
  { date: "2026-12-11", type: "SELL", units: "6", price: "105", fee: "0", transaction_id: "demo-close" }
].map(fill => ({ ...fill, instrument: { symbol: "NET", kind: "stock", currency: "USD" } }));

function simulatedTrade(stage: Stage): TradeLogEntry {
  const opening = demoFills.slice(0, 1);
  const [proposal] = proposals(opening, compare(opening, []), [], demoKey);
  const trade: TradeLogEntry = {
    ...initialTrade, id: "snaptrade-demo-net", importSource: "snaptrade",
    importRowKey: proposal.executions[0].sourceKey, portfolioTag: demoPortfolio,
    avgEntry: proposal.entry, shares: proposal.shares, exitPrice: 0, exitDate: "", closeTime: "",
    commission: 0, usedMargin: 1000, risk: 50, stopPrice: 95, takeProfitPrice: 110,
    pnl: 0, rMultiple: 0, returnPercent: 0, executions: proposal.executions,
    notes: "Sized for $50 of initial risk. Trim into strength and retain a stop for the remainder."
  };
  if (stage === "open") return trade;

  const journal: Journal = {
    id: trade.id, symbol: trade.symbol, side: trade.side, status: trade.status, group_role: "none",
    entry_date: trade.entryDate, exit_date: "", avg_entry: String(trade.avgEntry), exit_price: "0",
    pnl: 0, return_percent: 0, commission: 0, shares: trade.shares, hidden: false, executions: trade.executions
  };
  const fills = demoFills.slice(0, stage === "trim" ? 2 : 3);
  const [update] = positionUpdates(fills, compare(fills, [journal]), [journal], [journal], row => activityId(demoKey, row));
  return {
    ...trade, status: update.status as TradeLogEntry["status"], shares: update.shares,
    avgEntry: update.entry, exitPrice: update.exit, exitDate: update.end, pnl: update.pnl,
    rMultiple: update.pnl / trade.risk, returnPercent: update.percent, executions: update.executions
  };
}

function sampleExecutions(trade: TradeLogEntry): TradeExecution[] {
  const fill = (type: TradeExecution["type"], date: string, time: string, price: number, pnl: number): TradeExecution => {
    const id = trade.id + "-" + type.toLowerCase();
    return { id, type, date, time, price, pnl, shares: trade.shares, commission: 0,
      side: trade.side, source: "snaptrade", sourceKey: "snaptrade:" + id };
  };
  const fills = [fill("ENTRY", trade.entryDate, trade.openTime, trade.avgEntry, 0)];
  if (trade.exitDate) fills.push(fill("EXIT", trade.exitDate, trade.closeTime, trade.exitPrice, trade.pnl));
  return fills;
}

export function demoData(stage: Stage) {
  const trades = [simulatedTrade(stage), ...(sample.trades.slice(1) as TradeLogEntry[]).map((trade, index) => ({
    ...trade, portfolioTag: index % 3 === 2 ? "Demo IRA" : demoPortfolio, importSource: "snaptrade", executions: sampleExecutions(trade)
  }))];
  return { ...sample, user: { ...sample.user, name: "SnapTrade Demo" }, trades,
    portfolios: [demoPortfolio, "Demo IRA"], defaultPortfolio: demoPortfolio, portfolioMeta: {},
    brokerPortfolioSnapshots: [], equityHistory: [] };
}

export const demoHistoryAccounts = [demoPortfolio, "Demo IRA"];
export const demoHistoryFirst = "2025-10-01";
export const demoHistoryLast = marketDate;

// Sample transactions use the same daily candles displayed on their execution charts.
export function demoHistoryActivities(account: string, stage: Stage): Activity[] {
  const symbols = account === "Demo IRA" ? ["QQQ", "SPY", "IWM"] : ["MSFT", "AVGO", "COIN", "APP"];
  const rows: Activity[] = [];
  for (const [index, symbol] of symbols.entries()) {
    const candles = marketSeries[symbol];
    for (let offset = index * 3; offset + 7 < candles.length; offset += 34) {
      const entry = candles[offset], exit = candles[offset + 7];
      const count = 5 + index * 3;
      for (const [type, bar] of [["BUY", entry], ["SELL", exit]] as const) rows.push({
        transaction_id: `history-${account}-${symbol}-${bar.time}-${type}`,
        date: bar.time, type, units: String(count), price: String(bar.close), fee: "0.25",
        instrument: { symbol, kind: account === "Demo IRA" ? "etf" : "stock", currency: "USD" }
      });
    }
  }
  for (const trade of demoData(stage).trades.filter(t => t.portfolioTag === account && t.side === "LONG")) {
    for (const fill of trade.executions) rows.push({
      transaction_id: fill.id, date: fill.date, type: fill.type === "ENTRY" ? "BUY" : "SELL",
      units: String(fill.shares), price: String(fill.price), fee: String(fill.commission),
      instrument: { symbol: trade.symbol, kind: "stock", currency: "USD" }
    });
  }
  return rows;
}

export function demoReplay(stage: Stage) {
  const trade = simulatedTrade(stage);
  return { stage, trade, pending: demoFills[stages.indexOf(stage) + 1] ?? null };
}

function demoDailyCandles(symbol: string, stage: Stage): Candle[] {
  const normalized = symbol.toUpperCase().replace(/^#/, "");
  const trades = demoData(stage).trades.filter(trade => trade.symbol.toUpperCase().replace(/^#/, "") === normalized);
  if (!trades.length && Object.hasOwn(marketSeries, normalized)) return marketSeries[normalized];

  const fills = trades.filter(trade => trade.id !== "snaptrade-demo-net").flatMap(trade =>
    trade.executions.map(fill => ({ date: fill.date, price: fill.price }))
  );
  if (normalized === "NET") {
    fills.push(...demoFills.flatMap(fill => fill.date ? [{ date: fill.date, price: Number(fill.price) }] : []));
  }
  const pricesByDate = new Map<string, number[]>();
  for (const { date, price } of fills) {
    if (date && price > 0) pricesByDate.set(date, [...(pricesByDate.get(date) || []), price]);
  }
  const anchors = [...pricesByDate].map(([date, prices]) => ({
    day: Date.parse(date) / 86400000, price: prices.reduce((sum, price) => sum + price, 0) / prices.length
  })).sort((a, b) => a.day - b.day);

  const salt = symbolSeed(normalized);
  const walk = priceWalk(normalized, 0.027);
  const anchorPrice = anchors[0]?.price ?? 100;
  const firstDate = new Date(priceHistoryStart + "T00:00:00Z");
  const candles: Candle[] = [];
  for (let date = firstDate; date <= marketClose; date.setUTCDate(date.getUTCDate() + 1)) {
    const time = date.toISOString().slice(0, 10);
    const prices = pricesByDate.get(time) || [];
    if (!prices.length && (date.getUTCDay() === 0 || date.getUTCDay() === 6)) continue;
    const day = date.getTime() / 86400000;
    const rightIndex = anchors.findIndex(anchor => anchor.day >= day);
    const left = rightIndex === -1 ? anchors.at(-1) : anchors[rightIndex - 1];
    const right = rightIndex === -1 ? undefined : anchors[rightIndex];
    const fraction = left && right ? (day - left.day) / (right.day - left.day) : 0;
    const base = left && right
      ? left.price * (right.price / left.price) ** fraction
      : (left?.price ?? right?.price ?? anchorPrice);
    // Remove the accumulated movement at each known fill so the sample path meets every price anchor.
    const baseline = left && right
      ? walk(left.day) + (walk(right.day) - walk(left.day)) * fraction
      : walk(left?.day ?? right?.day ?? firstPriceDay);
    const close = Number((base * Math.exp(walk(day) - baseline)).toFixed(2));
    const previousClose = candles.at(-1)?.close ?? close;
    const open = Number((previousClose * (1 + (seededUnit(day * 47 + salt) - 0.5) * 0.009)).toFixed(2));
    const upperWick = 1 + seededUnit(day * 39 + salt) * 0.009;
    const lowerWick = 1 - seededUnit(day * 53 + salt) * 0.009;
    candles.push({ time, open, close, high: Math.max(open, close, ...prices) * upperWick,
      low: Math.min(open, close, ...prices) * lowerWick, volume: Math.round(1200000 + seededUnit(day * 31 + salt) * 700000) });
  }
  return candles;
}

function aggregateCandles(candles: Candle[], group: (candle: Candle) => string) {
  const groups = new Map<string, Candle>();
  for (const candle of candles) {
    const key = group(candle);
    const prior = groups.get(key);
    groups.set(key, prior ? {
      ...prior, high: Math.max(prior.high, candle.high), low: Math.min(prior.low, candle.low),
      close: candle.close, volume: (prior.volume || 0) + (candle.volume || 0)
    } : { ...candle });
  }
  return [...groups.values()];
}

function intradayCandles(days: Candle[]) {
  const newYorkClock = new Intl.DateTimeFormat("en-US", {
    timeZone: "America/New_York", timeZoneName: "shortOffset"
  });
  return days.flatMap(day => {
    const noon = new Date(day.time + "T16:00:00Z");
    const zone = newYorkClock.formatToParts(noon).find(part => part.type === "timeZoneName")?.value;
    const utcHour = zone === "GMT-4" ? 13 : 14;
    const opening = Date.parse(day.time + `T${utcHour}:30:00Z`);
    const seed = Math.floor(opening / 86400000);
    const middle = day.low + (day.high - day.low) * seededUnit(seed * 101);
    const extremes = seededUnit(seed) < 0.5 ? [day.low, day.high] : [day.high, day.low];
    const closes = [day.open, (day.open + middle) / 2, middle, middle, middle, (middle + day.close) / 2, day.close];
    closes[1 + Math.floor(seededUnit(seed * 19) * 2)] = extremes[0];
    closes[4 + Math.floor(seededUnit(seed * 23) * 2)] = extremes[1];
    return closes.map((close, index): Candle => {
      const open = closes[index - 1] ?? day.open;
      return { time: new Date(opening + index * 3600000).toISOString(), open, close,
        low: Math.min(open, close), high: Math.max(open, close), volume: (day.volume ?? 0) / closes.length };
    });
  });
}

export function demoCandles(symbol: string, stage: Stage, timeframe: MarketTimeframe = "1d"): Candle[] {
  const days = demoDailyCandles(symbol, stage);
  if (timeframe === "1d") return days;
  if (timeframe === "1mo") return aggregateCandles(days, day => day.time.slice(0, 7));
  if (timeframe === "1wk") return aggregateCandles(days, day => {
    const monday = new Date(day.time);
    monday.setUTCDate(monday.getUTCDate() - (monday.getUTCDay() + 6) % 7);
    return monday.toISOString().slice(0, 10);
  });
  const hours = intradayCandles(days.slice(-100));
  if (timeframe === "1h") return hours;
  const sessionGroups = new Map(hours.map((bar, index) => [
    bar.time, bar.time.slice(0, 10) + (index % 7 < 4 ? "-open" : "-afternoon")
  ]));
  return aggregateCandles(hours, bar => sessionGroups.get(bar.time)!);
}
