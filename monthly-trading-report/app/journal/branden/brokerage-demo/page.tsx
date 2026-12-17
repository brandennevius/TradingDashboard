"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import type { demoReplay } from "@/lib/public-journal-demo";

type Replay = ReturnType<typeof demoReplay>;

const dollars = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" });
const stages = [
  { key: "open", label: "Opened", detail: "Buy 10 shares" },
  { key: "trim", label: "Trimmed", detail: "Sell 4 shares" },
  { key: "closed", label: "Closed", detail: "Sell remaining shares" }
] as const;

const results: Record<string, string> = {
  verified: "SnapTrade returned linked accounts. Read-only connection verified.",
  empty: "Access authorized. No linked accounts were returned.",
  cancelled: "Authorization was cancelled.",
  invalid: "This authorization attempt expired. Start again.",
  client: "SnapTrade rejected the demo client credentials.",
  grant: "SnapTrade rejected the authorization code. Start again.",
  "missing-token": "SnapTrade returned no usable access token.",
  scope: "The token did not have the expected read-only scope.",
  exchange: "SnapTrade could not exchange the authorization code.",
  "account-error": "The SnapTrade account check did not complete.",
  unavailable: "OAuth is unavailable at this address."
};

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

  const currentStage = data ? stages.findIndex(stage => stage.key === data.stage) : 0;
  const trade = data?.trade;

  return (
    <section className="branden-journal-main reviewer-workflow">
      <header className="reviewer-hero">
        <div>
          <p className="reviewer-kicker">SnapTrade brokerage workflow</p>
          <h1>From broker fill<br /> to journal insight.</h1>
          <p>Replay a partial exit and see the same execution update your position, realized P&amp;L, and journal.</p>
          <span className="reviewer-sample"><i aria-hidden="true" /> Simulated brokerage data</span>
        </div>
        <aside aria-label="Demo trade" className="reviewer-position">
          <div className="reviewer-position-heading">
            <div><p className="reviewer-kicker">Sample position</p><strong>{trade?.symbol ?? "NET"}</strong></div>
            {trade && <span className="reviewer-pill">{stages[currentStage].label}</span>}
          </div>
          <dl>
            <div><dt>Shares open</dt><dd>{data?.stage === "closed" ? 0 : trade?.shares ?? "—"}</dd></div>
            <div><dt>Realized P&amp;L</dt><dd>{trade ? dollars.format(trade.pnl) : "—"}</dd></div>
            <div><dt>Return in R</dt><dd>{trade ? trade.rMultiple.toFixed(2) + "R" : "—"}</dd></div>
          </dl>
        </aside>
      </header>

      <div className="reviewer-workflow-grid">
        <section className="reviewer-panel" aria-labelledby="replay-title">
          <header className="reviewer-panel-heading">
            <div>
              <h2 id="replay-title">Replay an import</h2>
              <p>Review the position through its three execution stages.</p>
            </div>
            {data?.pending && <button type="button" className="reviewer-primary" disabled={pending} onClick={() => replay("apply")}>{pending ? "Applying…" : "Apply simulated fill"}</button>}
          </header>
          <ol className="reviewer-timeline">
            {stages.map((stage, index) => (
              <li key={stage.key} data-stage={index < currentStage ? "done" : index === currentStage ? "active" : "waiting"} aria-current={index === currentStage ? "step" : undefined}>
                <span aria-hidden="true" className="reviewer-step">{index + 1}</span>
                <span><strong>{stage.label}</strong><small>{stage.detail}</small></span>
              </li>
            ))}
          </ol>
          {error && <p className="status error" role="alert">{error}</p>}
          {trade && <div className="reviewer-executions">
            <h3>Recorded fills</h3>
            <table>
              <thead><tr><th>Side</th><th>Date</th><th>Shares</th><th>Price</th></tr></thead>
              <tbody>{trade.executions.map(fill => <tr key={fill.id}>
                <td><span className="reviewer-fill" data-side={fill.type}>{fill.type === "ENTRY" ? "Buy" : "Sell"}</span></td>
                <td>{fill.date}</td><td>{fill.shares}</td><td>{dollars.format(fill.price)}</td>
              </tr>)}</tbody>
            </table>
          </div>}
          <div className="reviewer-replay-action" aria-live="polite">
            {!data && !error && <span>Loading the sample position…</span>}
            {data?.pending && <>
              <div><strong>Next fill</strong><span>Sell {data.pending.units} shares at {dollars.format(Number(data.pending.price))}</span></div>
            </>}
            {data?.stage === "closed" && <strong>Position closed. Both exits are recorded in the journal.</strong>}
            {data && currentStage > 0 && <button type="button" className="reviewer-secondary" disabled={pending} onClick={() => replay("reset")}>Reset</button>}
          </div>
        </section>

        <aside className="reviewer-workflow-aside">
          <section className="reviewer-panel" aria-labelledby="inspect-title">
            <h2 id="inspect-title">Inspect the results</h2>
            <p>Follow the updated position through the journal.</p>
            <div className="reviewer-route-links">
              <Link href="/journal/branden/trade-log"><span><strong>Trade Log</strong><small>Executions and realized P&amp;L</small></span><span aria-hidden="true">↗</span></Link>
              <Link href="/journal/branden/open-positions"><span><strong>Open Positions</strong><small>Remaining shares and exposure</small></span><span aria-hidden="true">↗</span></Link>
              <Link href="/journal/branden/rprp"><span><strong>RPRP Sizer</strong><small>Position sizing from account equity</small></span><span aria-hidden="true">↗</span></Link>
              <Link href="/journal/branden/settings"><span><strong>Connection Health</strong><small>Account status and reconciliation</small></span><span aria-hidden="true">↗</span></Link>
            </div>
          </section>
          <section className="reviewer-panel" aria-labelledby="oauth-title">
            <h2 id="oauth-title">Verify SnapTrade OAuth</h2>
            <p>Optional read-only check using a SnapTrade Personal workspace with a linked brokerage.</p>
            {authorization?.available ? (
              <form action="/api/demo/snaptrade/start" method="post">
                <button className="reviewer-secondary" type="submit">Authorize with SnapTrade <span aria-hidden="true">↗</span></button>
              </form>
            ) : authorization && <Link className="reviewer-secondary" href={authorization.publicUrl}>Open the OAuth-enabled demo</Link>}
            {oauthResult && <p className="reviewer-oauth-result" data-verified={oauthResult === "verified"} role="status">{results[oauthResult] || "Authorization did not complete."}</p>}
          </section>
        </aside>
      </div>
    </section>
  );
}
