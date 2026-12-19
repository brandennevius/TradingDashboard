import { isHistoricalPortfolio } from "./historical-portfolio";
import type { AccountEquitySnapshot } from "./account-equity-history";
import type { BrokerRow } from "./broker-exposure";

export function defaultDrawdownBudget(
  portfolio: string,
  portfolios: string[],
  brokerRows: BrokerRow[],
  portfolioMeta: Record<string, { currentEquity?: number }>,
  history: AccountEquitySnapshot[],
  now = Date.now()
): number | undefined {
  const names = portfolio ? [portfolio] : [...new Set(portfolios.filter(name => name && !isHistoricalPortfolio(name)))];
  if (!names.length) return undefined;

  const snapshots = new Map<string, AccountEquitySnapshot>();
  for (const snapshot of history) {
    if (!Number.isFinite(snapshot.equity)) continue;
    const current = snapshots.get(snapshot.portfolioTag);
    if (!current || snapshot.date >= current.date) snapshots.set(snapshot.portfolioTag, snapshot);
  }

  let equity = 0;
  for (const name of names) {
    const snapshot = brokerRows.find(row => row.portfolio === name)?.snapshot;
    const age = now - Date.parse(snapshot?.asOf ?? "");
    const liveEquity = snapshot?.equity;
    const recordedEquity = portfolioMeta[name]?.currentEquity;
    const value = typeof liveEquity === "number" && Number.isFinite(liveEquity) && age >= 0 && age <= 86_400_000
      ? liveEquity
      : typeof recordedEquity === "number" && Number.isFinite(recordedEquity)
        ? recordedEquity
        : snapshots.get(name)?.equity;

    if (value === undefined) return undefined;
    equity += value;
  }

  const budget = Math.round(equity * 10) / 100;
  return Number.isFinite(budget) && budget > 0 ? budget : undefined;
}
