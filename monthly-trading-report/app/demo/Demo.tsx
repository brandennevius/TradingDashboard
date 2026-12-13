"use client";

import Link from "next/link";
import { DemoContext } from "@/lib/demo-portfolio";
import BrandenNavIcon from "../components/BrandenNavIcon";
import Dashboard from "../journal/branden/dashboard/page";
import TradeLog from "../journal/branden/trade-log/page";
import Calendar from "../journal/branden/calendar/page";
import SetupBuilder from "../journal/branden/setup-builder/page";
import Analyzer from "../journal/branden/strategy-analyzer/page";
import data from "./sample.json";

const views = [
  ["dashboard","Dashboard","dashboard",Dashboard],
  ["trade-log","Trade Log","journal",TradeLog],
  ["calendar","Calendar","calendar",Calendar],
  ["setup-builder","Setup Builder","setup",SetupBuilder],
  ["strategy-analyzer","Strategy Analyzer","benchmark",Analyzer],
] as const;

export default function Demo({view,tradeId}:{view:string;tradeId?:string}) {
  const Content = views.find(([key])=>key===view)?.[3] ?? Dashboard;
  const trade = data.trades.find(item=>item.id===tradeId);
  return <DemoContext.Provider value={true}>
    <main className="trade-log-shell branden-journal-shell branden-route-shell sidebar-expanded">
      <aside className="branden-journal-sidebar expanded">
        <div className="branden-sidebar-heading"><span className="branden-sidebar-title">Demo</span></div>
        <nav className="branden-sidebar-nav" aria-label="Demo portfolio">
          <div className="branden-sidebar-group">
            <p className="eyebrow">Simulated trades</p>
            <div className="branden-sidebar-group-items">
              {views.map(([slug,label,icon])=><Link key={slug} href={"/demo/"+slug} className={view===slug?"active":""} aria-current={view===slug?"page":undefined}>
                <span className="branden-sidebar-icon"><BrandenNavIcon name={icon}/></span>
                <span className="branden-sidebar-button-text">{label}</span>
              </Link>)}
              <Link href="/journal/branden/dashboard" prefetch={false}>Exit demo</Link>
            </div>
          </div>
        </nav>
      </aside>
      {trade ? <div className="branden-journal-content">
        <p className="eyebrow">{trade.entryDate} · {trade.setupTags[0]}</p>
        <h1>{trade.symbol} · {trade.status}</h1>
        <p>{trade.shares} shares at ${trade.avgEntry.toFixed(2)} · Stop ${trade.stopPrice.toFixed(2)}</p>
        <h2>{trade.status==="OPEN"?"Open position":trade.pnl.toLocaleString("en-US",{style:"currency",currency:"USD"})+" · "+trade.rMultiple.toFixed(2)+"R"}</h2>
        <p>{trade.notes}</p>
        <h3>Entry checklist</h3>
        {trade.checklistItems.map(c=><p key={c.id}>{c.criteria} · {"score" in c ? c.score+" / "+c.points : c.met?"Yes":"No"}</p>)}
        <Link className="trade-muted-button" href="/demo/trade-log">Back to trade log</Link>
      </div> : <Content/>}
    </main>
  </DemoContext.Provider>;
}
