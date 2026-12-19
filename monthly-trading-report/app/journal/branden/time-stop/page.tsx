"use client";
import { matchesPortfolioScope } from "@/lib/historical-portfolio";


import { usePortfolioSelection } from "@/lib/portfolio-selection";

import { chooseBrokerImportPortfolio } from "@/lib/broker-import-picker";

import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import TimeStopMonitor from "@/app/components/TimeStopMonitor";
import type { TradeLogEntry, TraderUser } from "@/lib/types";

type PortfolioSettingsResponse = {
  portfolios?: string[];
  defaultPortfolio?: string;
};

export default function BrandenTimeStopPage() {
  const [user, setUser] = useState<TraderUser | null>(null);
  const [trades, setTrades] = useState<TradeLogEntry[]>([]);
  const [defaultPortfolio, setDefaultPortfolio] = useState("");
  const [activePortfolio, setActivePortfolio, initializePortfolio] = usePortfolioSelection("");
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState("");
  const [status, setStatus] = useState("");
  const [isImporting, setIsImporting] = useState(false);
  const cfImportInputRef = useRef<HTMLInputElement | null>(null);
  const pendingImportPortfolioRef = useRef("");

  useEffect(() => {
    let cancelled = false;

    async function loadPageData() {
      setIsLoading(true);
      setError("");

      const tradesResponse = await fetch("/api/public/branden-open-positions", { cache: "no-store" });
      const publicData = (await tradesResponse.json().catch(() => ({}))) as PortfolioSettingsResponse & {
        error?: string;
        trades?: unknown;
        user?: TraderUser | null;
      };
      const tradesData = publicData;
      const portfoliosData = publicData;

      if (cancelled) {
        return;
      }

      if (!tradesResponse.ok) {
        setError(tradesData.error || "Could not load trades.");
        setIsLoading(false);
        return;
      }

      const nextDefaultPortfolio = String(portfoliosData.defaultPortfolio || "");
      setUser(publicData.user || null);
      setTrades(Array.isArray(tradesData.trades) ? tradesData.trades : []);
      setDefaultPortfolio(nextDefaultPortfolio);
      initializePortfolio(nextDefaultPortfolio);
      setIsLoading(false);
    }

    loadPageData().catch((loadError) => {
      if (!cancelled) {
        setError(loadError instanceof Error ? loadError.message : "Could not load time stop.");
        setIsLoading(false);
      }
    });

    return () => {
      cancelled = true;
    };
  }, []);

  const brandenTrades = useMemo(
    () => trades.filter((trade) => trade.userId === "branden" && !trade.hidden),
    [trades]
  );
  const openPositionCount = useMemo(
    () =>
      brandenTrades.filter((trade) => trade.status === "OPEN" && (matchesPortfolioScope(trade.portfolioTag, activePortfolio))).length,
    [activePortfolio, brandenTrades]
  );
  const canEditBrandenJournal = user?.id === "branden" && !user.readOnly;
  const sidebarActions = canEditBrandenJournal
    ? [
        {
          key: "import-broker-statement",
          label: "Import broker statement",
          icon: "I",
          disabled: isImporting,
          onClick: async () => {
            await choosePortfolioForImport();
          }
        }
      ]
    : [];

  async function choosePortfolioForImport() {
    const defaultValue = activePortfolio.trim() || defaultPortfolio.trim();
    const targetPortfolio = await chooseBrokerImportPortfolio(defaultValue, [], { input: cfImportInputRef.current, onChoose: portfolio => { pendingImportPortfolioRef.current = portfolio; } });

    if (targetPortfolio === null) {
      return "";
    }

    const normalized = targetPortfolio.trim();

    if (!normalized) {
      setStatus("Choose a portfolio before importing a broker statement.");
      return "";
    }

    pendingImportPortfolioRef.current = normalized;
    return normalized;
  }

  async function importBrokerStatement(files: FileList | null) {
    if (!files?.length || !canEditBrandenJournal) {
      return;
    }

    const targetPortfolio = pendingImportPortfolioRef.current.trim() || activePortfolio.trim();

    if (!targetPortfolio) {
      setStatus("Choose a portfolio before importing a broker statement.");
      return;
    }

    setIsImporting(true);
    setStatus("Importing broker statement...");

    const formData = new FormData();
    formData.append("file", files[0]);
    formData.append("portfolioTag", targetPortfolio);

    try {
      const response = await fetch("/api/import/cf-statement", {
        method: "POST",
        body: formData
      });
      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        setStatus(data.error || "Could not import broker statement.");
        return;
      }

      setStatus(
        `Broker statement imported. Open: ${data.openTrades}. Closed: ${data.closedTrades}. Updated: ${data.updated}.`
      );

      const tradesResponse = await fetch("/api/public/branden-open-positions", { cache: "no-store" });
      const portfoliosData = (await tradesResponse.json().catch(() => ({}))) as PortfolioSettingsResponse & {
        trades?: unknown;
      };

      if (tradesResponse.ok) {
        setTrades(Array.isArray(portfoliosData.trades) ? portfoliosData.trades : []);
        setDefaultPortfolio(String(portfoliosData.defaultPortfolio || ""));
      }

      setActivePortfolio(targetPortfolio);
    } finally {
      pendingImportPortfolioRef.current = "";
      setIsImporting(false);
    }
  }

  return (
    <div className="branden-journal-content">
        <input
          ref={cfImportInputRef}
          className="trade-file-input"
          type="file"
          accept="application/pdf,.pdf,application/xml,text/xml,.xml"
          disabled={isImporting || !canEditBrandenJournal}
          onChange={(event) => {
            importBrokerStatement(event.target.files);
            event.currentTarget.value = "";
          }}
        />

        <header className="branden-route-header">
          <div>
            <p className="eyebrow">Branden journal</p>
            <h1>Time Stop</h1>
            <span>{openPositionCount} open {openPositionCount === 1 ? "position" : "positions"}</span>
          </div>
          <nav className="branden-route-nav" aria-label="Branden journal pages">
            <Link href="/journal/branden/dashboard">Dashboard</Link>
            <Link href="/journal/branden/open-positions">Open Positions</Link>
            <Link className="active" href="/journal/branden/time-stop">Time Stop</Link>
          </nav>
        </header>

        {status ? <p className="status trade-log-status">{status}</p> : null}
        {error ? <p className="status error">{error}</p> : null}
        {isLoading ? <p className="status">Loading time stop...</p> : null}

        {!isLoading && !error ? <TimeStopMonitor trades={brandenTrades} activePortfolio={activePortfolio} /> : null}
      </div>
  );
}
