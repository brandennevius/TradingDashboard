import sample from "@/app/demo/sample.json";
import { activityId, proposals } from "./snaptrade-apply";
import { positionUpdates } from "./snaptrade-position";
import { compare, type Activity, type Journal } from "./snaptrade-preview";
import type { TradeExecution, TradeLogEntry } from "./types";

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
  const trades = demoData(stage).trades.filter(trade => trade.symbol === symbol.toUpperCase());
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
