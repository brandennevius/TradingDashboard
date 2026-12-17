"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import type { demoReplay } from "@/lib/public-journal-demo";

type Replay = ReturnType<typeof demoReplay>;

export default function BrokerageDemo() {
  const [authorization, setAuthorization] = useState<{ available: boolean; publicUrl: string } | null>(null);
  const [oauthResult, setOAuthResult] = useState("");
  const [data, setData] = useState<Replay | null>(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    setOAuthResult(params.get("oauth") || "");
    fetch("/api/demo/snaptrade/status").then(async response => {
      if (response.ok) setAuthorization(await response.json());
    }).catch(() => undefined);
    fetch("/api/demo/replay").then(async response => {
      if (!response.ok) throw new Error("Could not load the simulated brokerage.");
      setData(await response.json());
    }).catch(error => setError(error.message));
  }, []);

  async function replay(action: "apply" | "reset") {
    setPending(true);
    setError("");
    try {
      const response = await fetch("/api/demo/replay", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action, stage: data?.stage })
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error);
      setData(result);
    } catch (error) {
      setError(error instanceof Error ? error.message : "Could not apply the simulated fill.");
    } finally {
      setPending(false);
    }
  }

  return <section className="branden-journal-main">
    <header className="section-heading">
      <h1>Brokerage Sync</h1>
      <p>Preview a brokerage import and optionally verify a read-only SnapTrade connection.</p>
    </header>
    <section className="trade-entry-form">
    <h2>Verify a SnapTrade connection</h2>
    <p>Optional. Use a SnapTrade Personal workspace with a linked brokerage to run the account check.</p>
    {authorization?.available ? (
      <form action="/api/demo/snaptrade/start" method="post">
        <button className="trade-primary-button" type="submit">Authorize with SnapTrade</button>
      </form>
    ) : authorization && <p>OAuth is unavailable at this address. <Link href={authorization.publicUrl}>Open the reviewer URL</Link></p>}
    {oauthResult && <p role="status">{{
      verified: "SnapTrade returned linked accounts. Read-only connection verified.",
      empty: "SnapTrade authorized access. No linked accounts were returned.",
      cancelled: "Authorization was cancelled.",
      invalid: "This authorization attempt expired or could not be verified. Start again.",
      client: "SnapTrade rejected the demo client credentials. Check the preview configuration.",
      grant: "SnapTrade rejected the authorization code. Start again and check the registered callback URL if this repeats.",
      "missing-token": "SnapTrade returned no usable access token.",
      scope: "The token did not have the expected read-only scope.",
      exchange: "SnapTrade could not exchange the authorization code.",
      "account-error": "The SnapTrade account check did not complete.",
      unavailable: "OAuth is unavailable at this address."
    }[oauthResult] || "The authorization did not complete."}</p>}
    </section>
    <section className="trade-entry-form" style={{ marginTop: 16 }}>
    <h2>Replay a simulated import</h2>
    <p>Apply a simulated IBKR fill, then open the Trade Log or Dashboard to see the same position update.</p>
    {error && <p role="alert">{error}</p>}
    {data && <>
      <h2>{data.trade.symbol} · {data.trade.status === "OPEN" ? "Open" : "Closed"}</h2>
      <p>{data.trade.shares} shares · ${data.trade.pnl.toFixed(2)} realized · {data.trade.rMultiple.toFixed(2)}R</p>
      <p>Stop ${data.trade.stopPrice.toFixed(2)} · {data.trade.notes}</p>
      <h3>Recorded fills</h3>
      <ul>{data.trade.executions.map(fill => <li key={fill.id}>{fill.date} · {fill.type === "ENTRY" ? "Buy" : "Sell"} {fill.shares} at ${fill.price.toFixed(2)}</li>)}</ul>
      {data.pending && <>
        <h3>Next fill</h3>
        <p>{data.pending.date} · Sell {data.pending.units} at ${data.pending.price}</p>
        <button type="button" className="trade-primary-button" disabled={pending} onClick={() => replay("apply")}>Apply simulated fill</button>{" "}
      </>}
      <button type="button" className="trade-muted-button" disabled={pending} onClick={() => replay("reset")}>Reset demo</button>
      <p><Link href="/journal/branden/trade-log">Trade Log</Link>{" · "}<Link href="/journal/branden/dashboard">Dashboard</Link>{" · "}<Link href="/journal/branden/open-positions">Open Positions</Link></p>
    </>}
    </section>
  </section>;
}
