"use client";
import { matchesPortfolioScope } from "@/lib/historical-portfolio";


import { useEffect, useMemo, useState } from "react";
import type { BrokerPortfolioPosition, BrokerPortfolioSnapshot } from "@/lib/broker-portfolio-snapshot";
import type { TradeExecution, TradeLogEntry } from "@/lib/types";
import { portfolioExposure } from "@/lib/portfolio-exposure";

type Props = {
  trades: TradeLogEntry[];
  activePortfolio: string;
  onSelectTrade?: (tradeId: string) => void;
  portfolioMeta?: Record<string, PortfolioMeta>;
  brokerPortfolioSnapshots?: BrokerPortfolioSnapshot[];
  accountLossThreshold?: number | null;
};

type LatestPrice = {
  price: number | null;
  date: string;
  error?: string;
};

type RiskRow = {
  trade: TradeLogEntry;
  shares: number;
  entryPrice: number;
  stopLabel: string;
  currentPrice: number | null;
  priceDate: string;
  positionValue: number | null;
  floatingPnl: number | null;
  floatingPct: number | null;
  dollarRisk: number | null;
  stopOutcome: number | null;
  riskPct: number | null;
  weightPct: number | null;
  status: "ready" | "fallback" | "missing";
  note: string;
};

type OpenLot = {
  shares: number;
  price: number;
  commission: number;
};
type PortfolioMeta = {
  currentEquity?: number;
  statementEquity?: number;
  floatingPnl?: number;
  equitySource?: string;
  equityUpdatedAt?: string;
  equityStatementDate?: string;
};
function formatCurrency(value: number | null) {
  if (value === null || !Number.isFinite(value)) return "—";
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0
  }).format(Number.isFinite(value) ? value : 0);
}

function formatPrice(value: number | null) {
  if (value === null || !Number.isFinite(value) || value === 0) {
    return "-";
  }

  return new Intl.NumberFormat("en-US", {
    maximumFractionDigits: value < 10 ? 4 : 2
  }).format(value);
}

function formatPercent(value: number | null) {
  return value === null || !Number.isFinite(value) ? "—" : `${value.toFixed(2)}%`;
}

function pickLatestImportedMeta(portfolioMeta: Record<string, PortfolioMeta> | undefined) {
  if (!portfolioMeta) {
    return undefined;
  }

  return Object.values(portfolioMeta)
    .filter((meta) => Number.isFinite(Number(meta.currentEquity)) && Number(meta.currentEquity) > 0)
    .sort((a, b) => {
      const bTime = Date.parse(b.equityUpdatedAt || b.equityStatementDate || "");
      const aTime = Date.parse(a.equityUpdatedAt || a.equityStatementDate || "");
      return (Number.isFinite(bTime) ? bTime : 0) - (Number.isFinite(aTime) ? aTime : 0);
    })[0];
}

async function fetchLatestPrice(symbol: string): Promise<LatestPrice> {
  const response = await fetch(`/api/market-data/${encodeURIComponent(symbol)}?timeframe=1d`, { cache: "no-store" });
  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    return { price: null, date: "", error: data.error || `Could not load ${symbol}.` };
  }

  const candles = Array.isArray(data.candles) ? data.candles : [];
  const latest = [...candles].reverse().find((candle) => {
    const close = Number(candle?.close);
    return Boolean(candle?.time) && Number.isFinite(close) && close > 0;
  });

  return {
    price: Number(latest?.close) || null,
    date: latest?.time ? String(latest.time) : ""
  };
}

function positive(value: unknown) {
  const number = Number(value);
  return Number.isFinite(number) && number > 0 ? number : null;
}

function executionTimestamp(execution: TradeExecution) {
  return `${execution.date || "0000-00-00"}T${execution.time || "00:00:00"}`;
}

function remainingFifoLots(trade: TradeLogEntry) {
  const executions = [...(trade.executions || [])].sort((a, b) => executionTimestamp(a).localeCompare(executionTimestamp(b)));
  const lots: OpenLot[] = [];

  executions.forEach((execution) => {
    const shares = positive(execution.shares) ?? 0;
    const price = positive(execution.price) ?? 0;

    if (!shares || !price) {
      return;
    }

    if (execution.type === "ENTRY") {
      lots.push({ shares, price, commission: Number(execution.commission) || 0 });
      return;
    }

    let remainingExitShares = shares;

    while (remainingExitShares > 0.000001 && lots.length) {
      const lot = lots[0];
      const matchedShares = Math.min(remainingExitShares, lot.shares);
      lot.shares -= matchedShares;
      remainingExitShares -= matchedShares;

      if (lot.shares <= 0.000001) {
        lots.shift();
      }
    }
  });

  return lots.filter((lot) => lot.shares > 0.000001);
}

function fifoCostBasis(trade: TradeLogEntry, fallbackShares: number, fallbackEntryPrice: number) {
  const lots = remainingFifoLots(trade);
  const lotShares = lots.reduce((sum, lot) => sum + lot.shares, 0);

  if (!lotShares) {
    return {
      costBasis: fallbackEntryPrice * fallbackShares,
      averageEntry: fallbackEntryPrice,
      basisSource: "average_entry" as const
    };
  }

  const costBasis = lots.reduce((sum, lot) => sum + lot.price * lot.shares + lot.commission, 0);

  return {
    costBasis,
    averageEntry: costBasis / lotShares,
    basisSource: "fifo_lots" as const
  };
}

function brokerPositionForTrade(snapshot: BrokerPortfolioSnapshot | undefined, trade: TradeLogEntry) {
  if (
    snapshot
    && (trade.entryDate > snapshot.coverageDate
      || (trade.executions || []).some((execution) => execution.date > snapshot.coverageDate))
  ) {
    return undefined;
  }
  return snapshot?.openPositions.find(
    (position) => position.symbol.toUpperCase() === trade.symbol.toUpperCase() && position.side === trade.side
  );
}

function protectiveLevels(
  trade: TradeLogEntry,
  shares: number,
  storedStop: number | null,
  snapshot: BrokerPortfolioSnapshot | undefined
) {
  const exitDirection = trade.side === "LONG" ? "Sell" : "Buy";
  const stopOrders = (snapshot?.workingOrders || [])
    .filter((order) =>
      order.symbol.toUpperCase() === trade.symbol.toUpperCase()
      && order.direction === exitDirection
      && order.orderType === "STOP"
      && order.shares > 0
      && order.orderPrice > 0
    )
    .sort((a, b) => trade.side === "LONG" ? b.orderPrice - a.orderPrice : a.orderPrice - b.orderPrice);

  if (!stopOrders.length) {
    return storedStop ? [{ price: storedStop, quantity: shares }] : [];
  }

  const bracketStop = stopOrders.at(-1)!;
  const stagedStops = stopOrders.slice(0, -1);
  let remaining = shares;
  const levels: Array<{ price: number; quantity: number }> = [];
  stagedStops.forEach((order) => {
    const quantity = Math.min(order.shares, remaining);
    if (quantity > 0) {
      levels.push({ price: order.orderPrice, quantity });
      remaining -= quantity;
    }
  });
  if (remaining > 0) levels.push({ price: bracketStop.orderPrice, quantity: remaining });
  return levels;
}

export function buildOpenPositionRiskRow(
  trade: TradeLogEntry,
  price: LatestPrice | undefined,
  currentEquity: number | null,
  brokerPosition: BrokerPortfolioPosition | undefined,
  brokerSnapshot: BrokerPortfolioSnapshot | undefined
): RiskRow {
  const shares = positive(brokerPosition?.shares) ?? positive(trade.shares) ?? 0;
  const entryPrice = positive(brokerPosition?.entryPrice) ?? positive(trade.avgEntry) ?? 0;
  const marketPrice = positive(price?.price);
  const statementPrice = positive(brokerPosition?.currentPrice);
  const currentPrice = brokerSnapshot?.source === "SNAPTRADE_SANDBOX" ? statementPrice : marketPrice ?? statementPrice;
  const stopPrice = trade.importSource === "ibkr-flex-xml"
    ? positive(trade.stopPrice)
    : positive(brokerPosition?.stopPrice) ?? positive(trade.stopPrice);
  const storedRisk = Math.abs(Number(trade.risk) || 0);
  const positionValue = currentPrice && shares ? currentPrice * shares : null;
  const basis = fifoCostBasis(trade, shares, entryPrice);
  const effectiveEntryPrice = basis.averageEntry || entryPrice;
  const floatingPnl =
    currentPrice && shares && basis.costBasis
      ? trade.side === "SHORT"
        ? basis.costBasis - currentPrice * shares
        : currentPrice * shares - basis.costBasis
      : null;
  const floatingPct =
    basis.costBasis && floatingPnl !== null
      ? trade.side === "SHORT"
        ? (floatingPnl / basis.costBasis) * 100
        : (floatingPnl / basis.costBasis) * 100
      : null;
  const levels = protectiveLevels(trade, shares, stopPrice, brokerSnapshot);
  let stopOutcome: number | null = null;
  let barRisk: number | null = null;
  let status: RiskRow["status"] = "missing";
  let note = "Needs quantity-aware stop or saved risk data.";

  if (effectiveEntryPrice && currentPrice && shares && levels.length) {
    stopOutcome = levels.reduce(
      (total, level) => total + (trade.side === "SHORT"
        ? (effectiveEntryPrice - level.price) * level.quantity
        : (level.price - effectiveEntryPrice) * level.quantity),
      0
    );
    barRisk = levels.reduce(
      (total, level) => total + Math.max(0, trade.side === "SHORT"
        ? (level.price - currentPrice) * level.quantity
        : (currentPrice - level.price) * level.quantity),
      0
    );
    status = "ready";
    note = stopOutcome >= 0 ? "Stop locks profit versus average cost; BAR is current giveback to stop." : "Stop loss versus average cost.";
  } else if (storedRisk) {
    stopOutcome = -storedRisk;
    barRisk = storedRisk;
    status = "fallback";
    note = "Using the Trade Log's saved planned-risk fallback.";
  } else if (price?.error) {
    note = price.error;
  }

  return {
    trade,
    shares,
    entryPrice: effectiveEntryPrice,
    stopLabel: levels.map((level) => `${formatPrice(level.quantity)} @ ${formatPrice(level.price)}`).join("; ") || "—",
    currentPrice,
    priceDate: marketPrice ? price?.date || "" : statementPrice ? brokerSnapshot?.coverageDate || "" : "",
    positionValue,
    floatingPnl,
    floatingPct,
    dollarRisk: barRisk,
    stopOutcome,
    riskPct: currentEquity && barRisk !== null ? (barRisk / currentEquity) * 100 : null,
    weightPct: currentEquity && positionValue !== null ? (positionValue / currentEquity) * 100 : null,
    status,
    note: basis.basisSource === "fifo_lots" ? `${note} Floating P&L uses FIFO remaining-lot basis.` : note
  };
}

export default function OpenHeatDashboard({ trades, activePortfolio, onSelectTrade, portfolioMeta, brokerPortfolioSnapshots = [], accountLossThreshold = null }: Props) {
  const [prices, setPrices] = useState<Record<string, LatestPrice>>({});
  const [isLoadingPrices, setIsLoadingPrices] = useState(false);

  const brokerSnapshot = useMemo(
    () => brokerPortfolioSnapshots
      .filter((snapshot) => matchesPortfolioScope(snapshot.portfolioTag, activePortfolio))
      .sort((a, b) => b.coverageDate.localeCompare(a.coverageDate))[0],
    [activePortfolio, brokerPortfolioSnapshots]
  );
  const importedMeta = activePortfolio ? portfolioMeta?.[activePortfolio] : pickLatestImportedMeta(portfolioMeta);
  const sandbox = process.env.NEXT_PUBLIC_JOURNAL_DEMO === "1";
  const accountBalance = sandbox ? null : positive(brokerSnapshot?.balance) ?? positive(importedMeta?.currentEquity);
  const sandboxEquity = sandbox ? brokerPortfolioSnapshots.filter(s=>matchesPortfolioScope(s.portfolioTag,activePortfolio)).reduce((sum,s)=>sum+(s.currentEquity||0),0) : 0;
  const accountEquity = positive(sandboxEquity) ?? positive(brokerSnapshot?.currentEquity)
    ?? positive(brokerSnapshot?.statementEquity)
    ?? positive(importedMeta?.statementEquity);
  const importedPnl = Number(brokerSnapshot?.floatingPnl ?? importedMeta?.floatingPnl);
  const statementPnl = sandbox ? null : Number.isFinite(importedPnl)
    ? importedPnl
    : accountBalance !== null && accountEquity !== null
      ? accountEquity - accountBalance
      : null;

  const openPositions = useMemo(
    () =>
      trades
        .filter((trade) => trade.status === "OPEN")
        .filter((trade) => matchesPortfolioScope(trade.portfolioTag, activePortfolio))
        .sort((a, b) => a.symbol.localeCompare(b.symbol)),
    [trades, activePortfolio]
  );

  const symbols = useMemo(
    () => Array.from(new Set(openPositions.map((trade) => trade.symbol).filter(Boolean))),
    [openPositions]
  );

  useEffect(() => {
    let isMounted = true;

    async function loadPrices() {
      if (!symbols.length || process.env.NEXT_PUBLIC_JOURNAL_DEMO === "1") {
        setPrices({});
        return;
      }

      setIsLoadingPrices(true);
      const results = await Promise.all(symbols.map(async (symbol) => [symbol, await fetchLatestPrice(symbol)] as const));

      if (isMounted) {
        setPrices(Object.fromEntries(results));
        setIsLoadingPrices(false);
      }
    }

    loadPrices().catch(() => {
      if (isMounted) {
        setIsLoadingPrices(false);
      }
    });

    return () => {
      isMounted = false;
    };
  }, [symbols.join("|")]);

  const riskRows = useMemo(
    () => openPositions.map((trade) => {
      const sourceSnapshot = process.env.NEXT_PUBLIC_JOURNAL_DEMO === "1" ? brokerPortfolioSnapshots.find(s=>s.portfolioTag===trade.portfolioTag) : brokerSnapshot;
      const brokerPosition = brokerPositionForTrade(sourceSnapshot, trade);
      return buildOpenPositionRiskRow(
        trade,
        prices[trade.symbol],
        accountEquity,
        brokerPosition,
        brokerPosition ? sourceSnapshot : undefined
      );
    }),
    [openPositions, prices, accountEquity, brokerSnapshot, brokerPortfolioSnapshots]
  );

  const missingRiskCount = riskRows.filter((row) => row.status === "missing").length;
  const exposure = portfolioExposure(riskRows.map((row) => row.positionValue), accountEquity, accountLossThreshold);
  const fallbackRiskCount = riskRows.filter((row) => row.status === "fallback").length;
  const totalOpenHeat = missingRiskCount ? null : riskRows.reduce((sum, row) => sum + (row.dollarRisk || 0), 0);
  const netStopPnl = missingRiskCount ? null : riskRows.reduce((sum, row) => sum + (row.stopOutcome || 0), 0);
  const profitableStopProfit = missingRiskCount
    ? null
    : riskRows.reduce((sum, row) => sum + Math.max(0, row.stopOutcome || 0), 0);
  const balanceAtRiskPct = accountEquity && totalOpenHeat !== null ? (totalOpenHeat / accountEquity) * 100 : null;
  const statementPnlPct = accountEquity && statementPnl !== null ? (statementPnl / accountEquity) * 100 : null;
  const netStopPnlPct = accountEquity && netStopPnl !== null ? (netStopPnl / accountEquity) * 100 : null;
  const worstCaseEquity = accountEquity && totalOpenHeat !== null ? accountEquity - totalOpenHeat : null;
  const latestPriceDate = riskRows.map((row) => row.priceDate).filter(Boolean).sort().at(-1) || "—";
  const riskState = missingRiskCount ? "incomplete" : fallbackRiskCount ? "fallback" : "complete";
  const warningText = missingRiskCount
    ? `${missingRiskCount} open ${missingRiskCount === 1 ? "position is" : "positions are"} missing stop/risk data.`
    : fallbackRiskCount
      ? `${fallbackRiskCount} ${fallbackRiskCount === 1 ? "position uses" : "positions use"} saved Trade Log risk because a current quantity-aware stop plan is unavailable.`
      : "Every open position has a current quantity-aware downside-risk calculation.";

  return (
    <section className="open-heat-panel">
      <div className="column-settings-head">
        <div>
          <p className="eyebrow">REBAR / Balance at Risk</p>
          <h3>Open Positions</h3>
          <span>
            {openPositions.length} open {openPositions.length === 1 ? "position" : "positions"} · Position state through{" "}
            {brokerSnapshot?.coverageDate || importedMeta?.equityStatementDate || "Trade Log"} · Prices through {latestPriceDate}
          </span>
        </div>
        <span className={`open-heat-status ${riskState === "complete" ? "allowed" : "blocked"}`}>
          {riskState === "complete" ? "Risk data complete" : riskState === "fallback" ? "Trade Log fallback" : "Risk data incomplete"}
        </span>
      </div>

      <div className="open-heat-kpi-grid">
        <article>
          <span>Account equity</span>
          <strong>{formatCurrency(accountEquity)}</strong>
          <small>{sandbox ? "Captured SnapTrade Sandbox equity" : <>Balance {formatCurrency(accountBalance)} · Statement P&L {formatCurrency(statementPnl)} / {formatPercent(statementPnlPct)}</>}</small>
        </article>
        <article>
          <span>Balance at risk</span>
          <strong className={totalOpenHeat !== null && totalOpenHeat > 0 ? "open-heat-negative" : ""}>{formatCurrency(totalOpenHeat)}</strong>
          <small>{balanceAtRiskPct === null ? "—" : `-${formatPercent(balanceAtRiskPct)}`} if all current stops are hit</small>
        </article>
        <article>
          <span>Stop outcome</span>
          <strong className={netStopPnl !== null && netStopPnl >= 0 ? "open-heat-positive" : "open-heat-negative"}>{formatCurrency(netStopPnl)}</strong>
          <small>Profit locked {formatCurrency(profitableStopProfit)} · Net stop P&L {formatPercent(netStopPnlPct)}</small>
        </article>
        <article>
          <span>Worst-case equity</span>
          <strong>{formatCurrency(worstCaseEquity)}</strong>
          <small>Current equity minus balance at risk</small>
        </article>
      </div>

      <section aria-label="Portfolio exposure">
        <h3>Portfolio exposure</h3>
        <div className="open-heat-kpi-grid">
          <article>
            <span>{sandbox ? "Journal holdings exposure" : "Gross exposure"}</span>
            <strong>{formatCurrency(exposure.dollars)}</strong>
            {exposure.missingCount > 0 ? <small>{exposure.missingCount} positions missing price or quantity data</small> : null}
          </article>
          <article>
            <span>% of account equity</span>
            <strong>{formatPercent(exposure.equityPct)}</strong>
          </article>
          <article>
            <span>% of remaining drawdown</span>
            <strong>{formatPercent(exposure.drawdownPct)}</strong>
            {exposure.remainingDrawdown === 0 ? <small>No drawdown cushion remaining</small> : null}
          </article>
          <article>
            <span>Remaining drawdown</span>
            <strong>{formatCurrency(exposure.remainingDrawdown)}</strong>
            {accountLossThreshold === null ? <small>Account loss floor unavailable</small> : null}
          </article>
        </div>
      </section>

      <div className="open-heat-warning">
        <strong>{warningText}</strong>
      </div>

      <div className="open-heat-table-wrap">
        <table className="open-heat-table">
          <thead>
            <tr>
              <th>Symbol</th>
              <th>Side</th>
              <th>Shares</th>
              <th>Entry</th>
              <th>Current</th>
              <th>Stop</th>
              <th>Position value</th>
              <th>Portfolio weight</th>
              <th>Stop P&L</th>
              <th>B-A-R $</th>
              <th>B-A-R %</th>
              <th>Floating $</th>
              <th>Floating %</th>
            </tr>
          </thead>
          <tbody>
            {riskRows.map((row) => (
              <tr
                key={row.trade.id}
                className={onSelectTrade ? "clickable-row" : undefined}
                onClick={() => onSelectTrade?.(row.trade.id)}
              >
                <td>{row.trade.symbol}</td>
                <td>{row.trade.side}</td>
                <td>{formatPrice(row.shares)}</td>
                <td>{formatPrice(row.entryPrice)}</td>
                <td>
                  {formatPrice(row.currentPrice)}
                  {row.priceDate ? <span>{row.priceDate}</span> : null}
                </td>
                <td>{row.stopLabel}</td>
                <td>{formatCurrency(row.positionValue)}</td>
                <td>{formatPercent(row.weightPct)}</td>
                <td className={row.stopOutcome !== null && row.stopOutcome >= 0 ? "open-heat-positive" : "open-heat-negative"}>
                  {row.stopOutcome !== null && row.stopOutcome >= 0 ? "+" : ""}
                  {formatCurrency(row.stopOutcome)}
                </td>
                <td className={row.dollarRisk ? "open-heat-negative" : ""}>{formatCurrency(row.dollarRisk)}</td>
                <td className={row.riskPct ? "open-heat-negative" : ""}>{row.riskPct === null ? "—" : `-${formatPercent(row.riskPct)}`}</td>
                <td className={row.floatingPnl !== null && row.floatingPnl >= 0 ? "open-heat-positive" : "open-heat-negative"}>
                  {row.floatingPnl !== null && row.floatingPnl >= 0 ? "+" : ""}
                  {formatCurrency(row.floatingPnl)}
                </td>
                <td className={row.floatingPct !== null && row.floatingPct >= 0 ? "open-heat-positive" : "open-heat-negative"}>
                  {row.floatingPct !== null && row.floatingPct >= 0 ? "+" : ""}
                  {formatPercent(row.floatingPct)}
                </td>
              </tr>
            ))}
            {!riskRows.length ? (
              <tr>
                <td className="trade-empty" colSpan={13}>
                  No open positions in this portfolio.
                </td>
              </tr>
            ) : null}
          </tbody>
        </table>
      </div>
    </section>
  );
}
