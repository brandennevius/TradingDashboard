"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import type { demoReplay } from "@/lib/public-journal-demo";

type Replay = ReturnType<typeof demoReplay>;

export default function BrokerageDemo() {
  const [data, setData] = useState<Replay | null>(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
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

  return <section className="branden-journal-main" style={{ padding: "2rem", maxWidth: "56rem" }}>
    <p className="eyebrow">SnapTrade integration · Simulated account</p>
    <h1>Brokerage Sync</h1>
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
  </section>;
}
