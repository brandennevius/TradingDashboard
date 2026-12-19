"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import type { SandboxAccount } from "@/lib/demo-sandbox";

type Account = Pick<SandboxAccount,"key"|"name"|"coverage"|"orders"|"balances"> & {portfolio:string;transactions:number;activity:SandboxAccount["transactions"];positions:SandboxAccount["positions"]["results"]};
type Status = {available:boolean;publicUrl:string;capturedAt:string;accounts:Account[]};
const money = (value: string | null | undefined, currency="USD") => value==null?"—":Number(value).toLocaleString("en-US",{style:"currency",currency:currency || "USD"});
const results:Record<string,string>={
  verified:"SnapTrade Sandbox accounts and transactions imported.",
  connected:"Connection complete. Authorize again to import the accounts.",
  cancelled:"Authorization was cancelled.",invalid:"Authorization expired. Start again.",
  client:"SnapTrade rejected the client credentials.",grant:"SnapTrade rejected the authorization code.",
  scope:"Unexpected authorization scope.",exchange:"Could not exchange the authorization code.",
  "account-error":"Could not retrieve Sandbox account data. Retry authorization.",
  unavailable:"OAuth is unavailable at this address."
};

export default function BrokerageDemo(){
  const [status,setStatus]=useState<Status|null>(null);
  const [result,setResult]=useState("");
  const [error,setError]=useState("");
  useEffect(()=>{
    setResult(new URLSearchParams(window.location.search).get("oauth")||"");
    fetch("/api/demo/snaptrade/status",{cache:"no-store"}).then(async response=>{
      if(!response.ok)throw Error("Could not load Sandbox accounts.");
      setStatus(await response.json());
    }).catch(err=>setError(err.message));
  },[]);
  const accounts=status?.accounts||[];
  return <section className="branden-journal-main reviewer-workflow">
    <header className="reviewer-hero">
      <div><p className="reviewer-kicker">Brokerage integration</p><h1>Brokerage Sync</h1><p>Explore holdings, balances and transaction history supplied by SnapTrade Sandbox.</p>
      <span className="reviewer-sample"><i aria-hidden="true"/> SnapTrade Sandbox</span></div>
      <aside className="reviewer-position"><dl><div><dt>Accounts</dt><dd>{accounts.length}</dd></div><div><dt>Transactions</dt><dd>{accounts.reduce((sum,a)=>sum+a.transactions,0)}</dd></div></dl></aside>
    </header>
    <div className="reviewer-workflow-grid">
      <section className="reviewer-panel">
        <header className="reviewer-panel-heading"><div><h2>Connected accounts</h2>{status?.capturedAt&&<p>Captured {new Date(status.capturedAt).toLocaleString()}</p>}</div></header>
        {error&&<p role="alert">{error}</p>}
        {!status&&!error&&<p>Loading accounts…</p>}
        {status&&!accounts.length&&<p>Connect a Sandbox account to populate the journal.</p>}
        {accounts.map(account=><div className="reviewer-executions" key={account.key}>
          <h3>{account.portfolio}</h3><p>{account.name} · <Link href="/journal/branden/settings#sandbox-portfolio-links">Manage portfolio link</Link></p><p>Equity {money(account.balances.net_value?.amount,account.balances.net_value?.currency)} · {account.transactions} transactions · {account.orders.length} orders</p>
          {account.positions.length>0&&<table><thead><tr><th>Symbol</th><th>Units</th><th>Price</th></tr></thead><tbody>{account.positions.map((p,i)=><tr key={i}><td>{p.instrument.symbol}</td><td>{p.units??"—"}</td><td>{money(p.price,p.currency)}</td></tr>)}</tbody></table>}
          <details className="reviewer-executions"><summary><strong>Activity history ({account.transactions})</strong></summary>
            <p>{account.coverage.first || "Earliest available"} to {account.coverage.last || "Latest available"} UTC</p>
            <table><thead><tr><th>Date</th><th>Activity</th><th>Symbol</th><th>Units</th><th>Price</th></tr></thead><tbody>{account.activity?.map((t,i)=><tr key={t.transaction_id||i}><td>{t.date?.slice(0,10)}</td><td>{t.type?.replaceAll("_"," ")}</td><td>{t.instrument?.symbol||"—"}</td><td>{Number(t.units)?t.units:"—"}</td><td>{Number(t.price)?money(t.price,t.instrument?.currency):"—"}</td></tr>)}</tbody></table>
          </details>
          <details className="reviewer-executions"><summary><strong>Recent orders ({account.orders.length})</strong></summary>
            <table><thead><tr><th>Symbol</th><th>Status</th></tr></thead><tbody>{account.orders.map((o,i)=><tr key={i}><td>{o.symbol}</td><td>{o.status.replaceAll("_"," ")}</td></tr>)}</tbody></table>
          </details>
        </div>)}
      </section>
      <aside className="reviewer-workflow-aside">
        <section className="reviewer-panel"><h2>Connect with OAuth</h2><p>Explore a captured Sandbox snapshot or authorize your own Sandbox account to refresh data.</p>
          {status?.available?<form action="/api/demo/snaptrade/start" method="post"><button className="reviewer-primary" type="submit">{accounts.length?"Refresh Sandbox data":"Connect SnapTrade Sandbox"}</button></form>:status&&<Link className="reviewer-secondary" href={status.publicUrl}>Open OAuth-enabled demo</Link>}
          {result&&<p className="reviewer-oauth-result" role="status" data-verified={result==="verified"}>{results[result]||"Authorization did not complete."}</p>}
        </section>
        <section className="reviewer-panel"><h2>Explore your journal</h2><div className="reviewer-route-links">
          <Link href="/journal/branden/trade-log"><span><strong>Trade Log</strong><small>Reconstructed transactions</small></span></Link>
          <Link href="/journal/branden/open-positions"><span><strong>Open Positions</strong><small>Holdings and exposure</small></span></Link>
          <Link href="/journal/branden/rprp"><span><strong>RPRP Sizer</strong><small>Account equity</small></span></Link>
          <Link href="/journal/branden/settings#historical-import"><span><strong>Historical Import</strong><small>Analyze a selected date range</small></span></Link>
        </div></section>
      </aside>
    </div>
  </section>;
}
