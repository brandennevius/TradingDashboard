import sample from "@/app/demo/sample.json";
import { activityId, proposals } from "./snaptrade-apply";
import { positionUpdates } from "./snaptrade-position";
import { compare, type Activity, type Journal } from "./snaptrade-preview";
import { calculateGauge, type Candle } from "./market-gauge";
import { calculateTradeExcursion } from "./trade-excursion";
import { buildTradeMarketContext, type MarketArchive } from "./trade-market-context";
import type { TradeExecution, TradeLogEntry } from "./types";

const marketDate = "2026-12-11";
const marketClose = new Date(marketDate + "T22:00:00Z");
const marketBases = {
  SPY: 645, QQQ: 570, IWM: 230, NVDA: 180, MSFT: 480, META: 620, AMZN: 225,
  GOOGL: 285, AVGO: 345, TSLA: 420, AMD: 220, PLTR: 170, CRWD: 460, COIN: 265, APP: 670
};
const marketSeries: Record<string, Candle[]> = Object.fromEntries(Object.entries(marketBases).map(([symbol, base], idx) => {
  const candles: Candle[] = [];
  for (let day = new Date("2025-10-01T00:00:00Z"); day <= marketClose; day.setUTCDate(day.getUTCDate() + 1)) {
    if (day.getUTCDay() === 0 || day.getUTCDay() === 6) continue;
    const time = day.toISOString().slice(0, 10);
    const length = candles.length;
    const drift = [0.00055, 0.00084, 0.0004, -0.00036][idx % 4];
    const close = Number((base * (0.85 + drift * length + Math.sin(length / 11 + idx) * 0.025)).toFixed(2));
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

export function demoReplay(stage: Stage) {
  const trade = simulatedTrade(stage);
  return { stage, trade, pending: demoFills[stages.indexOf(stage) + 1] ?? null };
}

export function demoCandles(symbol: string, stage: Stage) {
  const normalized = symbol.toUpperCase().replace(/^#/, "");
  if (Object.hasOwn(marketSeries, normalized)) return marketSeries[normalized];
  const trades = demoData(stage).trades.filter(trade => trade.symbol.toUpperCase().replace(/^#/, "") === normalized);
  const reference = trades[0]?.avgEntry || 100;
  const salt = [...symbol].reduce((total, letter) => total + letter.charCodeAt(0), 0);
  return Array.from({ length: 200 }, (_, index) => {
    const date = new Date(Date.UTC(2026, 5, 1 + index)).toISOString().slice(0, 10);
    const tradeFill = trades.flatMap(trade => trade.executions).find(fill => fill.date === date);
    const close = Number((tradeFill?.price ?? reference * (0.85 + index / 900 + 0.03 * Math.sin((index + salt) / 7))).toFixed(2));
    const open = Number((close * (1 + Math.sin(index + salt) / 140)).toFixed(2));
    return { time: date, open, close, high: Math.max(open, close) * 1.014,
      low: Math.min(open, close) * 0.986, volume: 1200000 + (index * 33017 + salt * 8311) % 700000 };
  });
}
