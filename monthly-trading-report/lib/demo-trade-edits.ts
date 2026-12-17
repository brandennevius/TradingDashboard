import { normalizeTradeReviewSections } from "./trade-review";
import type { TradeLogEntry } from "./types";

export const demoTradeEditsCookie = "journal_demo_trade_edits";
export const demoTradeEditsLimit = 3200;

const numbers = [
  "avgEntry", "exitPrice", "stopPrice", "takeProfitPrice", "shares", "commission",
  "usedMargin", "risk", "pnl", "rMultiple", "returnPercent", "daysInTrade"
] as const;
const tags = ["setupTags", "mistakeTags", "customTags"] as const;
type TradeEdits = Partial<TradeLogEntry>;
type StoredEdits = Record<string, unknown>;

export function readDemoTradeEdits(value: string | undefined): StoredEdits {
  if (!value || value.length > demoTradeEditsLimit) return {};
  try {
    const decoded = JSON.parse(Buffer.from(value, "base64url").toString("utf8"));
    return decoded && typeof decoded === "object" && !Array.isArray(decoded) ? decoded : {};
  } catch { return {}; }
}

export function demoTradePatch(trade: TradeLogEntry, input: unknown): TradeEdits {
  if (!input || typeof input !== "object") return {};
  const values = input as Record<string, unknown>;
  const patch: TradeEdits = {};
  for (const key of numbers) {
    const value = values[key];
    if (typeof value === "number" && Number.isFinite(value)) patch[key] = value;
  }
  for (const key of tags) {
    const value = values[key];
    if (Array.isArray(value)) patch[key] = value.filter((item): item is string => typeof item === "string").slice(0, 12);
  }
  for (const key of ["manualGrade", "notes"] as const) {
    const value = values[key];
    if (typeof value === "string") patch[key] = value;
  }
  if (values.side === "LONG" || values.side === "SHORT") patch.side = values.side;
  if (values.status === "OPEN" || values.status === "WIN" || values.status === "LOSS" || values.status === "BREAKEVEN") patch.status = values.status;
  for (const key of ["entryDate", "exitDate"] as const) {
    const value = values[key];
    if (typeof value === "string" && (/^\d{4}-\d{2}-\d{2}$/.test(value) || (key === "exitDate" && value === ""))) patch[key] = value;
  }
  if (values.reviewSections && typeof values.reviewSections === "object") patch.reviewSections = normalizeTradeReviewSections(values.reviewSections);
  if (Array.isArray(values.checklistItems)) {
    const inputItems = values.checklistItems;
    patch.checklistItems = (trade.checklistItems || []).map(item => {
      const changed = inputItems.find(value => value && value.id === item.id);
      if (!changed) return item;
      const met = changed.met === true;
      const score = item.inputType === "points" && typeof changed.score === "number" && Number.isFinite(changed.score)
        ? Math.max(0, Math.min(item.points, changed.score))
        : met ? item.points : 0;
      return { ...item, met: score > 0, score };
    });
  }
  return patch;
}

export function applyDemoTradeEdits(trade: TradeLogEntry, edits: StoredEdits): TradeLogEntry {
  const input = edits[trade.id];
  const updatedAt = input && typeof input === "object" && "updatedAt" in input && typeof input.updatedAt === "string"
    && Number.isFinite(Date.parse(input.updatedAt)) ? input.updatedAt : trade.updatedAt;
  return { ...trade, ...demoTradePatch(trade, input), updatedAt };
}

export function saveDemoTradeEdits(trade: TradeLogEntry, edits: StoredEdits, body: unknown) {
  const next = { ...edits };
  if (body && typeof body === "object" && "reset" in body && body.reset === true) {
    delete next[trade.id];
  } else {
    const patch = demoTradePatch(trade, body);
    const changes = Object.entries(patch).filter(([key, value]) => JSON.stringify(value) !== JSON.stringify(trade[key as keyof TradeLogEntry]));
    if (changes.length) next[trade.id] = { ...Object.fromEntries(changes), updatedAt: new Date().toISOString() };
    else delete next[trade.id];
  }
  const value = Buffer.from(JSON.stringify(next)).toString("base64url");
  return value.length <= demoTradeEditsLimit ? { value, trade: applyDemoTradeEdits(trade, next) } : null;
}
