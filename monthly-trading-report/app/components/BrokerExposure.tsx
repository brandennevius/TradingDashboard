"use client";
import { useEffect, useState } from "react";
import { totals, type BrokerRow } from "@/lib/broker-exposure";

const money = (n: number | null) => n == null ? "—" : n.toLocaleString("en-US", {style:"currency",currency:"USD"});
const date = (value: string | null) => value ? new Date(value).toLocaleString() : "Unavailable";

export function useExposure(portfolio = "") {
  const [rows, setRows] = useState<BrokerRow[]>([]);
  const [revision, setRevision] = useState(0);
  const [message, setMessage] = useState("Checking brokerage balances…");
  useEffect(() => {
    const controller = new AbortController();
    setRows([]);
    setMessage("Checking brokerage balances…");
    fetch("/api/snaptrade/exposure", { cache: "no-store", signal: controller.signal })
      .then(async response => {
        if (controller.signal.aborted) return;
        if (response.status === 403) return setMessage("");
        if (!response.ok) throw Error();
        const data = await response.json();
        if (!controller.signal.aborted) {
          setRows(data);
          setMessage("");
        }
      }).catch(() => { if (!controller.signal.aborted) setMessage("Could not load brokerage data."); });
    return () => controller.abort();
  }, [revision]);
  const selected = rows.filter(row => !portfolio || row.portfolio === portfolio);
  return { rows: selected, message, total: totals(selected), refresh: () => setRevision(value => value + 1) };
}

export default function BrokerExposure({ data, health = false }: { data: ReturnType<typeof useExposure>; health?: boolean }) {
  const { rows, message, total, refresh } = data;
  const simulated = process.env.NEXT_PUBLIC_JOURNAL_DEMO === "1";
  if (!rows.length && !message && !health) return null;
  return <section className="branden-settings-card broker-exposure-card" style={{padding:16, marginBlock:12, background:"#fffdf6",border:"1px solid #dbe2d3",borderRadius:10}}>
    <div style={{display:"flex",justifyContent:"space-between",alignItems:"center",gap:12,flexWrap:"wrap"}}>
      <h2>{health ? "Brokerage connection health" : "Linked brokerage exposure"}</h2>
      {simulated && <a href="/journal/branden/brokerage-demo" className="trade-muted-button">Refresh Sandbox</a>}
      {!simulated && <button type="button" className="trade-muted-button" onClick={refresh}>Refresh balances</button>}
    </div>
    {message && <p role="status">{message}</p>}
    {!message && !rows.length && <p>Link a SnapTrade account to check its status.</p>}
    {rows.length > 0 && <>
      <p>{rows.length} linked {rows.length === 1 ? "portfolio" : "portfolios"} · USD{simulated ? " · SnapTrade Sandbox" : " · Broker snapshots may be delayed"}</p>
      <div className="broker-exposure-metrics" style={{display:"grid",gridTemplateColumns:"repeat(auto-fit,minmax(124px,1fr))",gap:12}}>
        {[["Equity",money(total.equity)],["Cash",money(total.cash)],["Buying power",money(total.buyingPower)],
          ["Gross invested",money(total.invested)],["Gross exposure",total.exposure == null ? "—" : total.exposure.toFixed(1)+"%"],
          ["Journal P&L · all dates",money(total.pnl)]].map(([label,value]) =>
          <div key={label}><small>{label}</small><strong style={{display:"block",fontSize:"1.15rem"}}>{value}</strong></div>)}
      </div>
      {rows.map(row => <div key={row.portfolio} style={{borderTop:"1px solid #ddd",marginTop:12,paddingTop:10}}>
        <strong>{row.portfolio}</strong>{(!simulated || health) && <> · {row.authorization}</>}
        {rows.length > 1 && <p>Equity {money(row.snapshot?.equity ?? null)} · Journal P&amp;L {money(row.pnl)}</p>}
        {row.snapshot && <p>Balances as of {date(row.snapshot.asOf)} · Positions as of {date(row.snapshot.positionsAsOf)}</p>}
        {health && <>
          {!simulated && <p>Last successful daily sync · {date(row.lastSync)}</p>}
          {row.failure && <p>Last recorded error · {row.failure}</p>}
          {row.review && <p>{row.review}</p>}
          {row.snapshot && (row.snapshot.differences.length ?
            <details open><summary>Position discrepancies ({row.snapshot.differences.length})</summary>
              {row.snapshot.differences.map((text,index) => <p key={index}>{text}</p>)}</details> : <p>Open quantities match the journal.</p>)}
        </>}
      </div>)}
      {<small>{simulated ? "Gross exposure includes captured USD positions, excluding cash equivalents. A dash indicates unavailable data." : "Gross exposure uses absolute stock and ETF market values. A dash indicates missing or unsupported data."}</small>}
    </>}
  </section>;
}
