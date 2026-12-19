"use client";
import BrokerExposure, { useExposure } from "@/app/components/BrokerExposure";

import { usePortfolioSelection } from "@/lib/portfolio-selection";

import { useEffect, useMemo, useState } from "react";
import RprpSizer from "@/app/components/RprpSizer";
import type { BrokerPortfolioSnapshot } from "@/lib/broker-portfolio-snapshot";
import type { TradeLogEntry, TraderUser } from "@/lib/types";

type PortfolioMeta = {
  currentEquity?: number;
  statementEquity?: number;
  floatingPnl?: number;
  equitySource?: string;
  equityUpdatedAt?: string;
  equityStatementDate?: string;
};

type PortfolioSettingsResponse = {
  portfolios?: string[];
  defaultPortfolio?: string;
  portfolioMeta?: Record<string, PortfolioMeta>;
  brokerPortfolioSnapshots?: BrokerPortfolioSnapshot[];
};

export default function BrandenRprpPage() {
  const [user, setUser] = useState<TraderUser | null>(null);
  const [trades, setTrades] = useState<TradeLogEntry[]>([]);
  const [snapshots,setSnapshots]=useState<BrokerPortfolioSnapshot[]>([]);
  const [portfolioMeta, setPortfolioMeta] = useState<Record<string, PortfolioMeta>>({});
  const [activePortfolio, setActivePortfolio, initializePortfolio] = usePortfolioSelection("");
  const brokerData = useExposure(activePortfolio);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let cancelled = false;

    async function loadPageData() {
      setIsLoading(true);
      setError("");

      const response = await fetch("/api/public/branden-open-positions", { cache: "no-store" });
      const data = (await response.json().catch(() => ({}))) as PortfolioSettingsResponse & {
        error?: string;
        trades?: unknown;
        user?: TraderUser | null;
      };

      if (cancelled) return;

      if (!response.ok) {
        setError(data.error || "Could not load open positions.");
        setIsLoading(false);
        return;
      }

      setUser(data.user || null);
      setTrades(Array.isArray(data.trades) ? data.trades : []);
      setPortfolioMeta(data.portfolioMeta || {});
      setSnapshots(data.brokerPortfolioSnapshots || []);
      initializePortfolio(String(data.defaultPortfolio || ""));
      setIsLoading(false);
    }

    loadPageData().catch((loadError) => {
      if (!cancelled) {
        setError(loadError instanceof Error ? loadError.message : "Could not load RPRP.");
        setIsLoading(false);
      }
    });

    return () => {
      cancelled = true;
    };
  }, []);

  const brandenTrades = useMemo(() => trades.filter((trade) => trade.userId === "branden" && !trade.hidden), [trades]);

  const demo=process.env.NEXT_PUBLIC_JOURNAL_DEMO === "1";
  const brokerMarks=useMemo(()=>{
    const totals=new Map<string,{shares:number,value:number}>();
    for(const snap of snapshots.filter(s=>!activePortfolio||s.portfolioTag===activePortfolio)){
      for(const position of snap.openPositions){
        if(position.currentPrice==null)continue;
        const group=totals.get(position.symbol)||{shares:0,value:0};
        group.shares+=Math.abs(position.shares);group.value+=Math.abs(position.shares)*position.currentPrice;
        totals.set(position.symbol,group);
      }
    }
    return Object.fromEntries([...totals].filter(([,p])=>p.shares>0).map(([symbol,p])=>[symbol,p.value/p.shares]));
  },[snapshots,activePortfolio]);
  return (
    <div className="branden-journal-content">
        {error ? <p className="status error">{error}</p> : null}
        {isLoading ? <p className="status">Loading RPRP portfolio data...</p> : null}
        <BrokerExposure data={brokerData} />
        {brokerData.rows.length > 0 && <p>{demo ? "Position sizing uses captured SnapTrade Sandbox equity and holdings. Volatility uses market data. Enter an equity value to override it." : activePortfolio && brokerData.total.sizing
          ? "RPRP uses SnapTrade equity from the last 24 hours. A manual entry overrides it."
          : "Select a linked portfolio with recent USD equity for SnapTrade sizing. Check the fallback equity below."}</p>}
        {!isLoading && !error ? <RprpSizer key={activePortfolio} trades={brandenTrades} activePortfolio={activePortfolio} brokerEquity={demo?brokerData.total.equity:undefined} brokerMarks={demo?brokerMarks:undefined} portfolioMeta={activePortfolio && brokerData.total.sizing ? { [activePortfolio]: { currentEquity: brokerData.total.sizing } } : portfolioMeta} /> : null}
      </div>
  );
}
