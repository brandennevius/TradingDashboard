import {positionUpdates, type PositionUpdate} from "./snaptrade-position";
import {issue,proposals,journalQuery,activityId} from "./snaptrade-apply";
import {randomBytes} from "node:crypto";
import type {Pool} from "pg";
import {choices} from "./snaptrade-links";
import type {TradeExecution} from "./types";

export type Journal = {id?:string;shares?:string|number;commission?:string|number;pnl?:string|number;return_percent?:string|number;status?:string;symbol:string;side:string;avg_entry:string;exit_price:string;entry_date:string;exit_date:string;executions:TradeExecution[];hidden:boolean;group_role:string};
export type Activity = {type?:string; date?:string; price?:string; units?:string; fee?:string; transaction_id?:string; instrument?:{symbol?:string;kind?:string;currency?:string}};
const positive=(x:unknown)=>Number.isFinite(Number(x)) && Number(x)>0;
const near=(a:number,b:number)=>Math.abs(a-b)<1e-7;

export function compare(rows:Activity[],journal:Journal[]){
  const fills=journal.flatMap(t=>(t.executions||[]).map(e=>({t,e})));
  const seen=new Set<string>();
  const used=new Set<TradeExecution>();
  return rows.map(r=>{
    const symbol=String(r.instrument?.symbol||"").toUpperCase();
    const day=String(r.date||"").slice(0,10);
    const qty=Math.abs(Number(r.units)),price=Number(r.price);
    const out=(status:string,detail:string)=>({day,symbol,side:r.type||"",qty:Number.isFinite(qty)?qty:"—",price:r.price??"—",fee:r.fee??"—",currency:r.instrument?.currency||"",status,detail});
    if (r.transaction_id && seen.has(r.transaction_id)) return out("Review","Repeated broker ID");
    if (r.transaction_id) seen.add(r.transaction_id);
    if(!symbol || !/^\d{4}-\d\d-\d\d$/.test(day) || !positive(qty) || !positive(price) ||
       !["stock","etf"].includes(r.instrument?.kind||"") || !["BUY","SELL"].includes(r.type||""))
      return out("Review","Unsupported instrument or incomplete fill");
    const same=(t:Journal)=>t.symbol.toUpperCase().replace(/^#/,"")===symbol;
    const candidates=fills.filter(({t,e})=>same(t)&&e.date===day&&
      ((e.type==="ENTRY")===(t.side==="LONG")?"BUY":"SELL")===r.type);
    const exact=candidates.filter(({e})=>near(Number(e.shares),qty)&&near(Number(e.price),price));
    const possible=exact.length?exact:candidates;
    if(!possible.length){
      const existing=journal.filter(t=>same(t)&&(t.entry_date===day||t.exit_date===day));
      return existing.length ? out("Review","Same-day journal trade without a matching execution")
        : out("Unmatched","No same-day execution. Check dates and partial fills.");
    }
    if(possible.length!==1) return out("Review",possible.length+" possible journal fills");
    const {t,e}=possible[0];
    if(used.has(e)) return out("Review","Another broker row matches this fill");
    if(exact.length) used.add(e);
    const journalPrice=Number(e.type==="ENTRY"?t.avg_entry:t.exit_price);
    const details=["Journal fill "+e.shares+" @ "+e.price];
    if(!exact.length) details.push("quantity or price differs");
    if(t.hidden||t.group_role!=="none") details.push("hidden or grouped trade");
    if(t.executions.filter(f=>f.type===e.type).length===1 && positive(journalPrice) && !near(journalPrice,price))
      details.push((e.type==="ENTRY"?"journal entry ":"journal exit ")+journalPrice+" retained");
    if(r.fee!=null && Math.abs(Math.abs(Number(r.fee))-Math.abs(Number(e.commission)))>0.00005) details.push("journal fee "+e.commission);
    return out(details.length>1?"Review":"Likely match",details.join(" · "));
  });
}

export async function preview(db:Pool, key:string, accounts:unknown[], token:string, request=fetch){
  const secret=process.env.APP_SECRET!;
  const matches=accounts.filter(a=>choices([a],secret)[0]?.key===key);
  if(matches.length!==1) throw Error("Account unavailable");
  const id=(matches[0] as {id:string}).id;
  const linked=async()=> (await db.query("SELECT portfolio FROM snaptrade_branden_links WHERE fingerprint=$1 AND portfolio IS NOT NULL",[key])).rows[0]?.portfolio;
  const portfolio=await linked();
  if(!portfolio) throw Error("Link unavailable");
  const now=Date.now();
  const start=new Date(now-29*86400000).toISOString().slice(0,10);
  const end=new Date(now).toISOString().slice(0,10);
  const url=new URL("https://api.snaptrade.com/accounts/"+encodeURIComponent(id)+"/transactions");
  url.search=new URLSearchParams({startDate:start,endDate:end,type:"BUY,SELL",limit:"250",offset:"0"}).toString();
  const res=await request(url,{headers:{Authorization:"Bearer "+token},cache:"no-store",redirect:"error",signal:AbortSignal.timeout(12000)});
  if(!res.ok) return {error:"transactions-"+res.status} as const;
  const {data,pagination}=await res.json();
  if(!Array.isArray(data)||data.some(r=>!r||typeof r!=="object")) throw Error("Invalid activities");
  const journal=await db.query<Journal>(journalQuery,[portfolio]);
  if(await linked()!==portfolio) throw Error("Link changed");
  const items=compare(data,journal.rows);
  const trades=Number(pagination?.total)===data.length ? proposals(data,items,journal.rows,key) : [];
  const snapshots = trades.length < items.length && journal.rows.some(t=>t.status==="OPEN" && t.executions?.[0]?.source==="snaptrade")
    ? await db.query("SELECT to_regclass('snaptrade_journal_batches') AS tbl") : null;
  const baseline = snapshots?.rows[0]?.tbl ? (await db.query(`SELECT x AS row FROM snaptrade_journal_batches b
    CROSS JOIN LATERAL jsonb_array_elements(b.inserted) x
    WHERE b.fingerprint=$1 AND b.portfolio=$2 AND NOT b.undone ORDER BY b.created DESC, b.batch DESC`,[key,portfolio])).rows.map(r=>r.row) : [];
  const updates = Number(pagination?.total)===data.length ? positionUpdates(data,items,journal.rows,baseline,r=>activityId(key,r)) : [];
  return {portfolio,start,end,total:pagination?.total,items,trades,updates,ticket:trades.length||updates.length?issue(key,portfolio,journal.rows,trades,updates):""};
}

const esc=(v:unknown)=>String(v).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
export function renderPreview(report:{ticket?:string;updates?:PositionUpdate[];trades?:ReturnType<typeof proposals>;portfolio:string;start:string;end:string;total?:number;items:ReturnType<typeof compare>}){
  const {portfolio,start,end,total,items}=report;
  const nonce=randomBytes(18).toString("base64");
  const counts=["Likely match","Review","Unmatched"].map(s=>items.filter(i=>i.status===s).length+" "+s.toLowerCase()).join(" &nbsp; / &nbsp; ");
  const table=items.map(i=>"<tr>"+[i.day,i.symbol,i.side,i.qty,i.price,i.currency,i.fee,i.status,i.detail].map(x=>"<td>"+esc(x)+"</td>").join("")+"</tr>").join("");
  const actions=(report.trades?.length || report.updates?.length) && report.ticket ? `<form method="post" action="/api/snaptrade/apply">
  <input type="hidden" name="ticket" value="${esc(report.ticket)}">
  <h2>Proposed changes in ${esc(portfolio)}</h2>
  <p>Select the imports and position updates you want to apply. The preview expires in 10 minutes.</p>
  ${(report.trades||[]).map(t=>`<p><label><input type="checkbox" name="symbol" value="${esc(t.symbol)}"> <b>${esc(t.symbol)}</b> · ${t.executions.length} fills · ${t.shares} shares at $${t.entry.toFixed(4)} · ${t.end?"Closed at $"+t.exit+" · net P&amp;L $"+t.pnl.toFixed(4):"Open"} · fees $${t.fees}</label></p>`).join("")}
  ${(report.updates||[]).map(t=>`<p><label><input type="checkbox" name="symbol" value="${esc("update:"+t.id)}"> <b>${esc(t.symbol)}</b> · ${t.added.length} new fills · ${t.end?"Closed":"Open · "+t.shares+" shares at $"+t.entry.toFixed(4)} · realized P&amp;L $${t.pnl.toFixed(4)}</label></p>`).join("")}
  <p><label><input type="checkbox" name="confirm" value="yes" required> I verified the selected trades and fills against my account.</label></p>
  <button type="submit">Apply Sync</button> &nbsp; <a href="/journal/branden/settings">Cancel</a></form>`:
  "<p>No eligible trades or position updates. Check any fills marked for review.</p>";
  const html=`<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sync preview</title><script nonce="${nonce}">history.replaceState(null,"","/api/snaptrade/callback")</script>
<style nonce="${nonce}">form{border-top:1px solid #ccd9c5;margin-top:24px}button{cursor:pointer;background:#38692e;color:white;padding:12px 22px;border:0;border-radius:6px;font-weight:bold}body{background:#faf9f2;color:#293727;font:16px/1.5 system-ui;margin:4%}a,strong{color:#38692e}h1{margin-bottom:0}section{overflow:auto}table{width:100%;text-align:left;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}td,th{padding:10px;border-bottom:1px solid #ccd9c5}th{background:#eaf1df}td:last-child{min-width:220px}</style>
<a href="/journal/branden/settings">← Back to Settings</a>
<h1>${esc(portfolio)} · Sync preview</h1><strong>Preview only. No changes until you apply.</strong>
<p>${start} through ${end} UTC · Showing ${items.length} of ${esc(total??"unknown")} broker transactions (first page, up to 250).</p>
<p>${counts}</p>
<p>Stock and ETF matches use symbol, UTC date, direction, quantity and price. Verify currency and fees separately. An unmatched fill may already belong to a journal trade.</p>
<section>${items.length?'<table><thead><tr><th>UTC date</th><th>Symbol</th><th>Side</th><th>Units</th><th>Broker price</th><th>Currency</th><th>Fee</th><th>Result</th><th>Journal comparison</th></tr></thead><tbody>'+table+'</tbody></table>':'No buys or sells returned for this period. Check the broker statement and data availability.'}</section>${actions}</html>`;
  return new Response(html,{headers:{"Content-Type":"text/html; charset=utf-8","Cache-Control":"private, no-store","Referrer-Policy":"same-origin","Content-Security-Policy":`default-src 'none'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'; style-src 'nonce-${nonce}'; script-src 'nonce-${nonce}'`}});
}
