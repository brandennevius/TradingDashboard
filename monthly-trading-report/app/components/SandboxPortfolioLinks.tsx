"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { usePortfolioSelection } from "@/lib/portfolio-selection";

type Account = { key: string; name: string; portfolio: string };
type Status = { accounts: Account[]; portfolios: string[] };

export default function SandboxPortfolioLinks() {
  const [data, setData] = useState<Status | null>(null);
  const [accountKey, setAccountKey] = useState("");
  const [destination, setDestination] = useState("");
  const [name, setName] = useState("");
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const [activePortfolio, setActivePortfolio] = usePortfolioSelection("");

  useEffect(() => {
    fetch("/api/demo/snaptrade/status", { cache: "no-store" })
      .then(async response => {
        if (!response.ok) throw Error("Could not load Sandbox portfolio links.");
        return response.json() as Promise<Status>;
      })
      .then(setData)
      .catch(error => setMessage(error.message));
  }, []);

  const account = data?.accounts.find(row => row.key === accountKey);
  const available = data?.portfolios.filter(portfolio => !data.accounts.some(row => row.portfolio === portfolio)) || [];

  function selectAccount(key: string) {
    setAccountKey(key);
    setName(data?.accounts.find(row => row.key === key)?.portfolio || "");
    setDestination("");
    setMessage("");
  }

  async function save(action: "rename" | "link") {
    if (!account || busy) return;
    const nextName = action === "rename" ? name.trim() : destination;
    setBusy(true);
    setMessage("");
    try {
      const response = await fetch("/api/demo/portfolios", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action, key: account.key, portfolio: account.portfolio, name: nextName })
      });
      const result = await response.json();
      if (!response.ok) throw Error(result.error || "Could not save portfolio link.");
      if (activePortfolio === account.portfolio) setActivePortfolio(nextName);
      window.location.reload();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Could not save portfolio link.");
      setBusy(false);
    }
  }

  return <article id="sandbox-portfolio-links" className="branden-settings-card">
    <h2>Brokerage portfolio links</h2>
    <p>Assign each Sandbox account to its own journal portfolio. Changes are saved in this browser.</p>
    {data?.accounts.length ? <>
      <dl>{data.accounts.map(row => <div key={row.key} className="settings-account">
        <dt>{row.name}</dt><dd><strong>{row.portfolio}</strong></dd>
      </div>)}</dl>
      <label>Brokerage account
        <select value={accountKey} onChange={event => selectAccount(event.target.value)} disabled={busy}>
          <option value="">Choose an account</option>
          {data.accounts.map(row => <option key={row.key} value={row.key}>{row.name} · {row.portfolio}</option>)}
        </select>
      </label>
      {account && <div className="settings-history-fields">
        <label>Rename linked portfolio
          <input value={name} maxLength={80} onChange={event => setName(event.target.value)} disabled={busy} />
        </label>
        <button type="button" className="trade-muted-button" disabled={busy || !name.trim() || name.trim() === account.portfolio} onClick={() => void save("rename")}>Rename portfolio</button>
        <label>Link to existing portfolio
          <select value={destination} onChange={event => setDestination(event.target.value)} disabled={busy || !available.length}>
            <option value="">Choose an unlinked portfolio</option>
            {available.map(portfolio => <option key={portfolio}>{portfolio}</option>)}
          </select>
        </label>
        <button type="button" className="trade-primary-button" disabled={busy || !destination} onClick={() => void save("link")}>Link portfolio</button>
      </div>}
      {!available.length && <p>Create an additional portfolio on the <Link href="/journal/branden/portfolios">Portfolios page</Link> to link it to an account.</p>}
    </> : data ? <p><Link href="/journal/branden/brokerage-demo">Connect a Sandbox account</Link> to manage portfolio links.</p> : <p>Loading portfolio links…</p>}
    {message && <p role="alert">{message}</p>}
  </article>;
}
