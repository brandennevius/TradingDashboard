"use client";
import { isHistoricalPortfolio, matchesPortfolioScope } from "@/lib/historical-portfolio";

import BrokerExposure, { useExposure } from "@/app/components/BrokerExposure";

import Link from "next/link";
import { useDemoPortfolio, demoRead } from "@/lib/demo-portfolio";

import { usePortfolioSelection } from "@/lib/portfolio-selection";

import dynamic from "next/dynamic";
import PositionSizeChart from "@/app/components/PositionSizeChart";
import type { AccountEquitySnapshot } from "@/lib/account-equity-history";
import { defaultDrawdownBudget } from "@/lib/drawdown-budget";
import { useRef, useEffect, useMemo, useState } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";
import type { SetupChecklistTemplate, TradeLogEntry, TraderUser } from "@/lib/types";
import { tradeNeedsReview } from "@/lib/trade-review";

const LegacyTradeDetailHost = dynamic(() => import("@/app/page"), {
  ssr: false
});

type DashboardResponse = {
  user?: TraderUser | null;
  trades?: TradeLogEntry[];
  portfolios?: string[];
  portfolioMeta?: Record<string, { currentEquity?: number }>;
  defaultPortfolio?: string;
  sandboxRange?: {start:string;end:string};
  setupChecklists?: SetupChecklistTemplate[];
  error?: string;
};

const chartTooltipStyle = {
  backgroundColor: "#fffaf0",
  border: "1px solid rgba(185, 214, 168, 0.95)",
  borderRadius: "10px",
  color: "#2f352d",
  fontWeight: 700
};

function currentDate() {
  const now = new Date();
  return `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, "0")}-${String(now.getDate()).padStart(2, "0")}`;
}

function currentMonthStartDate() {
  const now = new Date();
  return `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, "0")}-01`;
}

function currentYearStartDate() {
  return `${new Date().getFullYear()}-01-01`;
}

function money(value: number) {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0
  }).format(Number.isFinite(value) ? value : 0);
}

function percent(value: number) {
  return `${value >= 0 ? "+" : ""}${value.toFixed(2)}%`;
}

function signedMoney(value: number) {
  return `${value >= 0 ? "+" : ""}${money(value)}`;
}

function average(values: number[]) {
  return values.length ? values.reduce((total, value) => total + value, 0) / values.length : 0;
}

function sum(values: number[]) {
  return values.reduce((total, value) => total + value, 0);
}

function tradePnlDate(trade: TradeLogEntry) {
  return trade.exitDate || trade.entryDate;
}

function inDateRange(value: string, startDate: string, endDate: string) {
  if (!value) return false;
  if (startDate && value < startDate) return false;
  if (endDate && value > endDate) return false;
  return true;
}

function dateFromYmd(value: string) {
  const [year, month, day] = value.split("-").map(Number);
  return new Date(year, (month || 1) - 1, day || 1);
}

function ymdFromDate(value: Date) {
  return `${value.getFullYear()}-${String(value.getMonth() + 1).padStart(2, "0")}-${String(value.getDate()).padStart(2, "0")}`;
}

function addDays(value: Date, days: number) {
  const next = new Date(value);
  next.setDate(next.getDate() + days);
  return next;
}

function rangedExitExecutions(trade: TradeLogEntry, startDate: string, endDate: string) {
  return (trade.executions || []).filter(
    (execution) => execution.type === "EXIT" && inDateRange(execution.date, startDate, endDate)
  );
}

function tradeHasRangeActivity(trade: TradeLogEntry, startDate: string, endDate: string) {
  if (rangedExitExecutions(trade, startDate, endDate).length) return true;
  const activityDate = trade.exitDate || trade.entryDate;
  return inDateRange(activityDate, startDate, endDate);
}

function settledCostBasisForRange(trade: TradeLogEntry, startDate: string, endDate: string) {
  const exits = rangedExitExecutions(trade, startDate, endDate);
  const settledShares = exits.length
    ? exits.reduce((total, execution) => total + Number(execution.shares || 0), 0)
    : trade.status !== "OPEN"
      ? Number(trade.shares || 0)
      : 0;
  return Math.abs(Number(trade.avgEntry || 0) * settledShares);
}

const BREAKEVEN_R_THRESHOLD = 0.1;

function tradeStatusForPnl(pnl: number, closed: boolean, rMultiple = 0, hasRisk = true): TradeLogEntry["status"] {
  if (!closed) return "OPEN";
  if (hasRisk && Math.abs(rMultiple) < BREAKEVEN_R_THRESHOLD) return "BREAKEVEN";
  if (pnl > 0) return "WIN";
  if (pnl < 0) return "LOSS";
  return "BREAKEVEN";
}

function normalizedTradeStatus(trade: TradeLogEntry): TradeLogEntry["status"] {
  return tradeStatusForPnl(Number(trade.pnl || 0), trade.status !== "OPEN", Number(trade.rMultiple || 0), trade.risk > 0);
}

function countsAsSettledTrade(trade: TradeLogEntry) {
  const hasPartialExits = trade.customTags.some((tag) => tag.trim().toLowerCase() === "partial exits");
  return trade.status !== "OPEN" || (hasPartialExits && Number(trade.pnl || 0) !== 0);
}

function countsAsClosedLifecycleTrade(trade: TradeLogEntry) {
  return trade.status !== "OPEN" && Boolean(trade.exitDate);
}

function tradeForRange(trade: TradeLogEntry, startDate: string, endDate: string) {
  const exits = rangedExitExecutions(trade, startDate, endDate);
  if (!exits.length) return trade;
  const pnl = exits.reduce((total, execution) => total + Number(execution.pnl || 0), 0);
  const rMultiple = trade.risk ? pnl / trade.risk : 0;
  return {
    ...trade,
    pnl,
    rMultiple,
    status: tradeStatusForPnl(pnl, trade.status !== "OPEN", rMultiple, trade.risk > 0),
    exitDate: exits[exits.length - 1]?.date || trade.exitDate
  };
}

function primarySetupName(trade: TradeLogEntry) {
  return trade.setupTags?.[0] || "Unassigned";
}

function effectiveGrade(trade: TradeLogEntry, setupTemplates: SetupChecklistTemplate[]) {
  if (trade.manualGrade) return trade.manualGrade;
  const template = setupTemplates.find((item) => item.setupName === primarySetupName(trade));
  if (!template) return "C";
  const score = (trade.checklistItems || []).reduce((total, item) => total + (item.met ? item.points : 0), 0);
  const band = (template.gradeBands || []).find((gradeBand) => score >= gradeBand.minScore && (gradeBand.maxScore === null || score <= gradeBand.maxScore));
  return band?.label || "C";
}

function longestTradeStreak(trades: TradeLogEntry[], status: "WIN" | "LOSS") {
  let longest = 0;
  let current = 0;
  trades.forEach((trade) => {
    if (normalizedTradeStatus(trade) === status) {
      current += 1;
      longest = Math.max(longest, current);
    } else if (normalizedTradeStatus(trade) !== "BREAKEVEN") {
      current = 0;
    }
  });
  return longest;
}

export default function BrandenDashboardPage() {
  const demo = useDemoPortfolio();
  const [tradeId, setTradeId] = useState("");
  const [user, setUser] = useState<TraderUser | null>(null);
  const [trades, setTrades] = useState<TradeLogEntry[]>([]);
  const [equityHistory, setEquityHistory] = useState<AccountEquitySnapshot[]>([]);
  const [equityPortfolios, setEquityPortfolios] = useState<string[]>([]);
  const [equityError, setEquityError] = useState("");
  const [portfolioMeta, setPortfolioMeta] = useState<Record<string, { currentEquity?: number }>>({});
  const [setupTemplates, setSetupTemplates] = useState<SetupChecklistTemplate[]>([]);
  const [activePortfolio, setActivePortfolio, initializePortfolio] = usePortfolioSelection("");
  const brokerData = useExposure(activePortfolio);
  const [startDate, setStartDate] = useState(demo ? "2026-09-21" : currentMonthStartDate());
  const [endDate, setEndDate] = useState(demo ? "2026-12-13" : currentDate());
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!demo) setTradeId(new URLSearchParams(window.location.search).get("tradeId") || "");
  }, []);

  useEffect(() => {
    if (tradeId) return;
    let cancelled = false;

    async function loadDashboard() {
      setIsLoading(true);
      setError("");
      const [response, equityResponse] = await Promise.all([
        demo ? demoRead() : fetch("/api/journal/branden/trade-log", { cache: "no-cache" }),
        demo ? Promise.resolve(Response.json({ equityHistory: [] })) : fetch("/api/journal/branden/equity-history", { cache: "no-cache" }).catch(() => null)
      ]);
      const equityData = await equityResponse?.json().catch(() => ({}));
      const data = (await response.json().catch(() => ({}))) as DashboardResponse;

      if (cancelled) return;

      if (!response.ok) {
        setError(data.error || "Could not load dashboard.");
        setIsLoading(false);
        return;
      }

      const nextDefaultPortfolio = String(data.defaultPortfolio || "");
      if(process.env.NEXT_PUBLIC_JOURNAL_DEMO === "1" && data.sandboxRange?.start && data.sandboxRange?.end){setStartDate(data.sandboxRange.start);setEndDate(data.sandboxRange.end);}
      setUser(data.user || null);
      setTrades(Array.isArray(data.trades) ? data.trades : []);
      setEquityHistory(Array.isArray(equityData?.equityHistory) ? equityData.equityHistory : []);
      setEquityPortfolios(Array.isArray(data.portfolios) ? data.portfolios : []);
      setEquityError(equityResponse?.ok ? "" : "Account equity history could not be loaded.");
      setPortfolioMeta(data.portfolioMeta || {});
      setSetupTemplates(Array.isArray(data.setupChecklists) ? data.setupChecklists : []);
      initializePortfolio(nextDefaultPortfolio);
      setIsLoading(false);
    }

    loadDashboard().catch((loadError) => {
      if (!cancelled) {
        setError(loadError instanceof Error ? loadError.message : "Could not load dashboard.");
        setIsLoading(false);
      }
    });

    return () => {
      cancelled = true;
    };
  }, [tradeId]);

  const visibleTrades = useMemo(() => trades.filter((trade) => trade.userId === "branden" && !trade.hidden), [trades]);
  const historyScope=useRef("");
  useEffect(()=>{
    if(!isHistoricalPortfolio(activePortfolio)){historyScope.current="";return;}
    if(historyScope.current===activePortfolio)return;
    const selected=visibleTrades.filter(trade=>trade.portfolioTag===activePortfolio);
    if(!selected.length)return;
    historyScope.current=activePortfolio;
    setStartDate(selected.map(trade=>trade.entryDate).sort()[0]);
    setEndDate(selected.map(trade=>trade.exitDate||trade.entryDate).sort().at(-1)!);
  },[activePortfolio,visibleTrades]);
  const filteredTrades = useMemo(
    () =>
      visibleTrades
        .filter((trade) => matchesPortfolioScope(trade.portfolioTag, activePortfolio))
        .filter((trade) => tradeHasRangeActivity(trade, startDate, endDate))
        .map((trade) => tradeForRange(trade, startDate, endDate)),
    [activePortfolio, endDate, startDate, visibleTrades]
  );
  const closedTrades = useMemo(() => filteredTrades.filter(countsAsSettledTrade), [filteredTrades]);
  const summary = useMemo(() => {
    const wins = closedTrades.filter((trade) => normalizedTradeStatus(trade) === "WIN");
    const losses = closedTrades.filter((trade) => normalizedTradeStatus(trade) === "LOSS");
    const grossWin = wins.reduce((total, trade) => total + trade.pnl, 0);
    const grossLoss = Math.abs(losses.reduce((total, trade) => total + trade.pnl, 0));
    const orderedClosedTrades = [...closedTrades].sort((a, b) => tradePnlDate(a).localeCompare(tradePnlDate(b)));
    const settledCostBasis = closedTrades.reduce((total, trade) => total + settledCostBasisForRange(trade, startDate, endDate), 0);
    const netPnl = closedTrades.reduce((total, trade) => total + trade.pnl, 0);

    return {
      netPnl,
      percentReturn: settledCostBasis ? (netPnl / settledCostBasis) * 100 : 0,
      totalR: closedTrades.reduce((total, trade) => total + trade.rMultiple, 0),
      totalTrades: closedTrades.length,
      winRate: closedTrades.length ? (wins.length / closedTrades.length) * 100 : 0,
      profitFactor: grossLoss ? grossWin / grossLoss : grossWin ? grossWin : 0,
      expectancy: closedTrades.length ? closedTrades.reduce((total, trade) => total + trade.rMultiple, 0) / closedTrades.length : 0,
      avgRWin: wins.length ? average(wins.map((trade) => trade.rMultiple)) : 0,
      avgRLoss: losses.length ? average(losses.map((trade) => trade.rMultiple)) : 0,
      averageWin: wins.length ? average(wins.map((trade) => trade.pnl)) : 0,
      averageLoss: losses.length ? Math.abs(average(losses.map((trade) => trade.pnl))) : 0,
      averageRisk: closedTrades.length ? average(closedTrades.map((trade) => trade.risk || 0)) : 0,
      longestWinStreak: longestTradeStreak(orderedClosedTrades, "WIN"),
      longestLossStreak: longestTradeStreak(orderedClosedTrades, "LOSS"),
      needsReview: filteredTrades.filter((trade) => tradeNeedsReview(trade, setupTemplates)).length
    };
  }, [closedTrades, endDate, filteredTrades, setupTemplates, startDate]);

  const pnlChartData = useMemo(() => {
    let cumulativePnl = 0;
    return [...closedTrades]
      .sort((a, b) => tradePnlDate(a).localeCompare(tradePnlDate(b)))
      .map((trade) => {
        cumulativePnl += trade.pnl;
        return {
          label: tradePnlDate(trade),
          pnl: trade.pnl,
          cumulativePnl,
          cumulativePnlPositive: cumulativePnl >= 0 ? cumulativePnl : 0,
          cumulativePnlNegative: cumulativePnl < 0 ? cumulativePnl : 0
        };
      });
  }, [closedTrades]);

  const rChartData = useMemo(() => {
    let cumulativeR = 0;
    const grouped = closedTrades.reduce<Record<string, number>>((groups, trade) => {
      const date = tradePnlDate(trade);
      groups[date] = (groups[date] || 0) + trade.rMultiple;
      return groups;
    }, {});

    return Object.entries(grouped)
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([label, totalR]) => {
        cumulativeR += totalR;
        return { label, totalR, cumulativeR };
      });
  }, [closedTrades]);

  const rDistributionData = useMemo(() => {
    const buckets = [
      { bucket: "< -2R", min: -Infinity, max: -2 },
      { bucket: "-2 to -1R", min: -2, max: -1 },
      { bucket: "-1 to 0R", min: -1, max: 0 },
      { bucket: "0 to 1R", min: 0, max: 1 },
      { bucket: "1 to 2R", min: 1, max: 2 },
      { bucket: "> 2R", min: 2, max: Infinity }
    ];
    return buckets.map((bucket) => ({
      bucket: bucket.bucket,
      trades: closedTrades.filter((trade) => trade.rMultiple >= bucket.min && trade.rMultiple < bucket.max).length
    }));
  }, [closedTrades]);

  const gradePerformanceData = useMemo(() => {
    const grouped = closedTrades.reduce<Record<string, { trades: number; totalR: number }>>((groups, trade) => {
      const grade = effectiveGrade(trade, setupTemplates);
      groups[grade] = groups[grade] || { trades: 0, totalR: 0 };
      groups[grade].trades += 1;
      groups[grade].totalR += trade.rMultiple;
      return groups;
    }, {});
    return Object.entries(grouped).map(([grade, value]) => ({
      grade,
      trades: value.trades,
      avgR: value.trades ? value.totalR / value.trades : 0
    }));
  }, [closedTrades, setupTemplates]);

  if (tradeId) {
    return <LegacyTradeDetailHost />;
  }

  return (
    <div className="branden-journal-content" suppressHydrationWarning>
        <header className="branden-route-header">
          <div>
            <p className="eyebrow">{process.env.NEXT_PUBLIC_JOURNAL_DEMO === "1" ? "Portfolio overview" : "Branden journal"}</p>
            <h1>Dashboard</h1>
            <span>{isLoading ? "Loading dashboard..." : `${summary.totalTrades} closed trades in view`}</span>
          </div>
          {process.env.NEXT_PUBLIC_JOURNAL_DEMO === "1" && <Link href="/journal/branden/brokerage-demo" className="reviewer-secondary">Brokerage workflow <span aria-hidden="true">↗</span></Link>}
        </header>

        {error ? <p className="status error">{error}</p> : null}

        {!demo && <BrokerExposure data={brokerData} />}
        <div className="trade-date-filters trade-toolbar-filters">
          <label>
            Start date
            <input type="date" value={startDate} onChange={(event) => setStartDate(event.target.value)} />
          </label>
          <label>
            End date
            <input type="date" value={endDate} onChange={(event) => setEndDate(event.target.value)} />
          </label>
          <div className="trade-date-quick-filters">
            <button className="trade-muted-button" type="button" onClick={() => { setStartDate(currentMonthStartDate()); setEndDate(currentDate()); }}>
              Month to date
            </button>
            <button className="trade-muted-button" type="button" onClick={() => { setStartDate(currentYearStartDate()); setEndDate(currentDate()); }}>
              Year to date
            </button>
          </div>
        </div>

        {isLoading ? <p className="status">Loading dashboard...</p> : null}

        {!isLoading ? (
          <>
            <div className="trade-chart-rows">
              <PositionSizeChart key={activePortfolio} equityHistory={equityHistory} equityPortfolios={equityPortfolios} equityError={equityError} trades={visibleTrades} portfolio={activePortfolio} startDate={startDate} endDate={endDate} suggestedBudget={defaultDrawdownBudget(activePortfolio, equityPortfolios, brokerData.rows, portfolioMeta, equityHistory)} />

              <div className="trade-chart-row trade-chart-row-two">
                <article className="trade-chart-panel top-chart">
                  <div className="trade-chart-heading"><h3>Settled P&amp;L</h3><span>i</span></div>
                  <strong className={summary.netPnl >= 0 ? "trade-positive" : "trade-negative"}>{money(summary.netPnl)}</strong>
                  <span className={summary.percentReturn >= 0 ? "trade-positive" : "trade-negative"}>{percent(summary.percentReturn)} return on settled cost basis</span>
                  <ResponsiveContainer width="100%" height={320}>
                    <AreaChart data={pnlChartData} margin={{ top: 18, right: 12, bottom: 8, left: 4 }}>
                      <defs>
                        <linearGradient id="dashboardSettledPnlPositiveGradient" x1="0" x2="0" y1="0" y2="1">
                          <stop offset="0%" stopColor="#4f7045" stopOpacity={0.78} />
                          <stop offset="72%" stopColor="#83b56d" stopOpacity={0.28} />
                          <stop offset="100%" stopColor="#dff2d8" stopOpacity={0.06} />
                        </linearGradient>
                        <linearGradient id="dashboardSettledPnlNegativeGradient" x1="0" x2="0" y1="0" y2="1">
                          <stop offset="0%" stopColor="#f4d6d1" stopOpacity={0.08} />
                          <stop offset="28%" stopColor="#c8796f" stopOpacity={0.28} />
                          <stop offset="100%" stopColor="#a85757" stopOpacity={0.72} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 5" stroke="rgba(47, 53, 45, 0.16)" vertical={false} />
                      <XAxis dataKey="label" axisLine={false} tickLine={false} tick={{ fill: "#6f7469", fontSize: 11 }} minTickGap={22} />
                      <YAxis axisLine={false} tickLine={false} tick={{ fill: "#6f7469", fontSize: 11 }} tickFormatter={(value) => money(Number(value))} width={62} />
                      <ReferenceLine y={0} stroke="rgba(111, 116, 105, 0.34)" strokeDasharray="4 4" />
                      <Tooltip contentStyle={chartTooltipStyle} formatter={(value) => money(Number(value))} labelFormatter={(label) => `Date: ${label}`} />
                      <Area type="monotone" dataKey="cumulativePnlPositive" stroke="none" fill="url(#dashboardSettledPnlPositiveGradient)" baseValue={0} dot={false} activeDot={false} isAnimationActive={false} />
                      <Area type="monotone" dataKey="cumulativePnlNegative" stroke="none" fill="url(#dashboardSettledPnlNegativeGradient)" baseValue={0} dot={false} activeDot={false} isAnimationActive={false} />
                      <Area type="monotone" dataKey="cumulativePnl" stroke="#4f7045" strokeWidth={2.8} fill="transparent" dot={false} activeDot={{ r: 5, strokeWidth: 0, fill: "#4f7045" }} />
                    </AreaChart>
                  </ResponsiveContainer>
                </article>

                <article className="trade-chart-panel top-chart">
                  <div className="trade-chart-heading"><h3>Total R Return</h3><span>R</span></div>
                  <strong className={summary.totalR >= 0 ? "trade-positive" : "trade-negative"}>{summary.totalR.toFixed(2)}R</strong>
                  <ResponsiveContainer width="100%" height={320}>
                    <AreaChart data={rChartData} margin={{ top: 18, right: 12, bottom: 8, left: 4 }}>
                      <defs>
                        <linearGradient id="dashboardFilteredRGradient" x1="0" x2="0" y1="0" y2="1">
                          <stop offset="0%" stopColor="#6f8f5f" stopOpacity={0.86} />
                          <stop offset="70%" stopColor="#6f8f5f" stopOpacity={0.34} />
                          <stop offset="100%" stopColor="#6f8f5f" stopOpacity={0.04} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 5" stroke="rgba(47, 53, 45, 0.16)" vertical={false} />
                      <XAxis dataKey="label" axisLine={false} tickLine={false} tick={{ fill: "#6f7469", fontSize: 11 }} minTickGap={22} />
                      <YAxis axisLine={false} tickLine={false} tick={{ fill: "#6f7469", fontSize: 11 }} tickFormatter={(value) => `${Number(value).toFixed(1)}R`} width={54} />
                      <Tooltip contentStyle={chartTooltipStyle} formatter={(value, name) => [`${Number(value).toFixed(2)}R`, name === "cumulativeR" ? "Cumulative R" : "Daily R"]} labelFormatter={(label) => `Trade date: ${label}`} />
                      <Area type="monotone" dataKey="cumulativeR" stroke="#4f7045" strokeWidth={2.4} fill="url(#dashboardFilteredRGradient)" dot={false} activeDot={{ r: 5, strokeWidth: 0 }} />
                      <Line type="monotone" dataKey="totalR" stroke="#8c6a4a" strokeWidth={1.8} dot={false} />
                    </AreaChart>
                  </ResponsiveContainer>
                </article>
              </div>

              <div className="trade-chart-row trade-chart-row-two">
                <article className="trade-chart-panel top-chart">
                  <div className="trade-chart-heading"><h3>R distribution</h3><span>R</span></div>
                  <ResponsiveContainer width="100%" height={320}>
                    <BarChart data={rDistributionData} margin={{ top: 24, right: 16, bottom: 8, left: -18 }}>
                      <CartesianGrid strokeDasharray="3 5" stroke="rgba(47, 53, 45, 0.16)" vertical={false} />
                      <XAxis dataKey="bucket" axisLine={false} tickLine={false} tick={{ fill: "#6f7469", fontSize: 11 }} interval={0} />
                      <YAxis allowDecimals={false} axisLine={false} tickLine={false} tick={{ fill: "#6f7469", fontSize: 11 }} />
                      <Tooltip contentStyle={chartTooltipStyle} />
                      <Bar dataKey="trades" fill="#8c6a4a" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </article>

                <article className="trade-chart-panel top-chart">
                  <div className="trade-chart-heading"><h3>R by checklist grade</h3><span>G</span></div>
                  <ResponsiveContainer width="100%" height={320}>
                    <BarChart data={gradePerformanceData} margin={{ top: 24, right: 16, bottom: 8, left: -12 }}>
                      <CartesianGrid strokeDasharray="3 5" stroke="rgba(47, 53, 45, 0.16)" vertical={false} />
                      <XAxis dataKey="grade" axisLine={false} tickLine={false} tick={{ fill: "#6f7469", fontSize: 11 }} />
                      <YAxis axisLine={false} tickLine={false} tick={{ fill: "#6f7469", fontSize: 11 }} tickFormatter={(value) => `${Number(value).toFixed(1)}R`} width={46} />
                      <Tooltip contentStyle={chartTooltipStyle} formatter={(value, name) => [name === "avgR" ? `${Number(value).toFixed(2)}R` : String(value), name === "avgR" ? "Avg R" : "Trades"]} />
                      <Bar dataKey="avgR" name="Avg R" fill="#6f8f5f" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </article>
              </div>
            </div>
          </>
        ) : null}
      </div>
  );
}
