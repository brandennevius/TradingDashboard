import type { TradeLogEntry, TradeLogInput, TradeReviewSections } from "./types";

export type CfStatementReplacementTrade = TradeLogInput & { id?: string };

const CF_SYSTEM_TAGS = new Set([
  "CF Statement",
  "Open Position",
  "Closed Transaction",
  "Partial exits",
  "Needs review",
  "Incomplete fill history",
  "Quantity unavailable",
  "Combined trade",
  "Auto recalculated"
]);

function tradeManualKey(trade: Pick<TradeLogEntry | TradeLogInput, "symbol" | "side" | "entryDate" | "openTime">) {
  return [trade.symbol, trade.side, trade.entryDate, trade.openTime || ""].join("|");
}

function hasManualReviewData(trade: TradeLogEntry) {
  return Boolean(
    trade.risk ||
      trade.setupTags.length ||
      trade.mistakeTags.length ||
      trade.manualGrade ||
      trade.emotion ||
      trade.tradeQuality ||
      trade.checklistItems.length ||
      trade.notes ||
      trade.reviewSections ||
      trade.screenshots.length ||
      trade.chartLinks.length
  );
}

function findManualOpenAdoptionCandidate(rebuiltTrade: TradeLogInput, existingTrades: TradeLogEntry[]) {
  if (rebuiltTrade.status !== "OPEN") return null;

  const candidates = existingTrades.filter(
    (trade) =>
      !trade.hidden &&
      trade.importSource !== "cf-statement-pdf" &&
      trade.userId === rebuiltTrade.userId &&
      trade.portfolioTag === rebuiltTrade.portfolioTag &&
      trade.status === "OPEN" &&
      trade.symbol === rebuiltTrade.symbol &&
      trade.side === rebuiltTrade.side &&
      trade.entryDate === rebuiltTrade.entryDate &&
      hasManualReviewData(trade)
  );

  if (candidates.length === 1) return candidates[0];

  const exactTimeCandidates = candidates.filter((trade) => tradeManualKey(trade) === tradeManualKey(rebuiltTrade));
  return exactTimeCandidates.length === 1 ? exactTimeCandidates[0] : null;
}

function combineReviewText(primary = "", carryover = "") {
  return [...new Set([primary, carryover].filter(value => value.trim()))].join("\n\n");
}

function combineReviewSections(primary?: TradeReviewSections, carryover?: TradeReviewSections) {
  if (!primary || !carryover) return primary || carryover;
  const keys = Object.keys(primary) as (keyof TradeReviewSections)[];
  return Object.fromEntries(keys.map(key => [key, combineReviewText(primary[key], carryover[key])])) as TradeReviewSections;
}

export function applyManualFieldsToCfStatementTrade(
  rebuiltTrade: TradeLogInput,
  existingTrades: TradeLogEntry[]
): CfStatementReplacementTrade {
  existingTrades = existingTrades.filter(trade => trade.importSource !== "manual-merge");
  const exact = existingTrades.find((trade) => trade.importRowKey === rebuiltTrade.importRowKey);
  const fallback = existingTrades.find((trade) => tradeManualKey(trade) === tradeManualKey(rebuiltTrade));
  const manualOpenAdoption = findManualOpenAdoptionCandidate(rebuiltTrade, existingTrades);
  const existing = exact || fallback || manualOpenAdoption;

  if (!existing) {
    return rebuiltTrade;
  }

  // Earlier imports could store the carryover as a separate open row.
  // Fold its review fields into the surviving row when both refer to this cycle.
  const carryover = rebuiltTrade.importRowKey.startsWith("cf-cycle:") && rebuiltTrade.customTags.includes("Incomplete fill history")
    ? existingTrades.find(trade =>
      trade.id !== existing.id &&
      trade.importSource === "cf-statement-pdf" &&
      trade.importRowKey === `cf-baseline:${rebuiltTrade.symbol}:${rebuiltTrade.side}:${rebuiltTrade.entryDate}` &&
      tradeManualKey(trade) === tradeManualKey(rebuiltTrade))
    : undefined;
  const combined = (first: string[], second: string[] = []) => [...new Set([...first, ...second])];
  const manualTags = combined(existing.customTags, carryover?.customTags).filter(tag => !CF_SYSTEM_TAGS.has(tag));
  const setups = combined(existing.setupTags, carryover?.setupTags);
  const mistakes = combined(existing.mistakeTags, carryover?.mistakeTags);
  const checklistIds = new Set(existing.checklistItems.map(item => item.id));
  const checklist = [...existing.checklistItems, ...(carryover?.checklistItems || []).filter(item => !checklistIds.has(item.id))];
  const screenshots = combined(existing.screenshots, carryover?.screenshots);
  const chartLinks = combined(existing.chartLinks, carryover?.chartLinks);

  return {
    ...rebuiltTrade,
    id: manualOpenAdoption?.id,
    risk: existing.risk || carryover?.risk || rebuiltTrade.risk,
    setupTags: setups.length ? setups : rebuiltTrade.setupTags,
    mistakeTags: mistakes.length ? mistakes : rebuiltTrade.mistakeTags,
    customTags: combined(rebuiltTrade.customTags, manualTags),
    manualGrade: existing.manualGrade || carryover?.manualGrade || rebuiltTrade.manualGrade,
    emotion: existing.emotion || carryover?.emotion || rebuiltTrade.emotion,
    tradeQuality: existing.tradeQuality || carryover?.tradeQuality || rebuiltTrade.tradeQuality,
    checklistItems: checklist.length ? checklist : rebuiltTrade.checklistItems,
    notes: combineReviewText(existing.notes, carryover?.notes) || rebuiltTrade.notes,
    reviewSections: combineReviewSections(existing.reviewSections, carryover?.reviewSections) || rebuiltTrade.reviewSections,
    screenshots: screenshots.length ? screenshots : rebuiltTrade.screenshots,
    chartLinks: chartLinks.length ? chartLinks : rebuiltTrade.chartLinks,
    hidden: exact ? existing.hidden : rebuiltTrade.hidden
  };
}
