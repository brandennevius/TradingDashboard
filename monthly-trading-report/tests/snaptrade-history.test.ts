import assert from "node:assert/strict";
import test from "node:test";
import { Pool } from "pg";
import { historyRange, readHistory, reconstructHistory, historyPreview, applyHistory } from "../lib/snaptrade-history";
import { completedDay } from "../lib/snaptrade-history-coverage";
import { choices } from "../lib/snaptrade-links";
import { matchesPortfolioScope } from "../lib/historical-portfolio";
import { buildAccountEquityHistory } from "../lib/account-equity-history";
import type { Activity } from "../lib/snaptrade-preview";

function fill(id: string, date: string, type: string, units: number, price: number, symbol="ABC"): Activity {
  return { transaction_id: id, date, type, units: String(units), price: String(price), fee: "1", instrument: { symbol, kind: "stock", currency: "USD" } };
}
const fills = [fill("1","2024-01-01","BUY",10,100),fill("2","2024-01-03","SELL",10,110),
  fill("3","2024-02-01T14:30:00Z","BUY",10,100),fill("4","2024-02-01T15:30:00Z","SELL",4,110),
  fill("5","2024-02-02","BUY",4,102),fill("6","2024-02-05","SELL",10,115),fill("7","2024-03-01","BUY",3,110)];
test("historical range validates actual dates, ordering and completed UTC days",()=>{
  assert.equal(historyRange("",completedDay(),"Review").start,"");
  for(const start of ["2024-02-30","2025-01-01"]) assert.throws(()=>historyRange(start,"2024-12-31","Review"));
});
test("history reconstructs repeated long cycles and scales, excluding pre-range and open positions",()=>{
  const result=reconstructHistory([...fills].reverse(),"account",{start:"2024-02-01",end:"2024-03-02"});
  assert.equal(result.outsideRange,1);
  assert.equal(result.trades.length,1);
  const [trade]=result.trades;
  assert.equal(trade.pnl,178);
  assert.equal(trade.executions.reduce((total,e)=>total+e.pnl,0),trade.pnl);
  assert.equal(trade.shares,14);
  assert.deepEqual(result.review,["ABC (open at end date)"]);
});
test("carry-in sells, timestamp ambiguity, repeated IDs and splits require review",()=>{
  for(const rows of [[fills[1],fills[0]].map((r,i)=>({...r,date:`2024-01-0${i+1}`})),
    [fills[0],{...fills[1],date:fills[0].date}], [fills[0],fills[0]], [fills[0],fills[1],{...fills[0],type:"SPLIT"}]]) {
    const result=reconstructHistory(rows,"account",{start:"",end:"2024-03-02"});
    assert.equal(result.trades.length,0); assert.equal(result.review.length,1);
  }
});
test("history requests all pages from earliest available date and fails on incomplete results",async()=>{
  let offset=0;
  const mock: typeof fetch=async(input)=>{
    const url=new URL(String(input));
    assert.equal(url.searchParams.has("startDate"),false);
    assert.equal(url.searchParams.get("offset"),String(offset));
    const data=fills.slice(offset,offset+2), previous=offset; offset+=data.length;
    return Response.json({data,pagination:{total:fills.length,offset:previous}});
  };
  assert.deepEqual(await readHistory("account","token","2024-03-02",mock),fills);
  await assert.rejects(readHistory("account","token","2024-03-02",async()=>Response.json({data:[],pagination:{total:5,offset:0}})),/incomplete/);
});
test("history portfolios appear only in explicitly selected analysis scope",()=>{
  assert.equal(matchesPortfolioScope("History / IBKR",""),false);
  assert.equal(matchesPortfolioScope("History / IBKR","History / IBKR"),true);
  assert.equal(matchesPortfolioScope("IBKR",""),true);
  assert.deepEqual(buildAccountEquityHistory([{portfolioTag:"IBKR",date:"2024-01-01",equity:100}], ["IBKR","History / Review"],"","2024-01-01","2024-01-01"),[{date:"2024-01-01 23:59:59",accountEquity:100}]);
});

const socket=process.env.SNAPTRADE_HISTORY_TEST_SOCKET;
test("historical import saves a separate portfolio atomically and rejects replay",{skip:!socket},async()=>{
  assert.ok(socket?.startsWith("/tmp/snaptest."));
  const db=new Pool({host:socket,database:"postgres",max:1});
  process.env.APP_SECRET="test-history";
  try {
    await db.query(`CREATE TABLE app_settings(key text PRIMARY KEY,value jsonb NOT NULL,updated_at timestamptz DEFAULT NOW());
      INSERT INTO app_settings(key,value) VALUES('branden_portfolio_names','{"portfolios":["Live"],"defaultPortfolio":"Live"}');
      CREATE TABLE trade_logs(id text PRIMARY KEY,user_id text,portfolio_tag text,import_source text,import_row_key text,symbol text,side text,status text,entry_date text,exit_date text,
        avg_entry numeric,exit_price numeric,shares numeric,commission numeric,pnl numeric,return_percent numeric,days_in_trade numeric,executions jsonb);
      INSERT INTO trade_logs(id,user_id,portfolio_tag,pnl) VALUES('existing','branden','Live',15);`);
    const account={id:"account",sync_status:{transactions:{first_transaction_date:"2024-01-01",last_successful_sync:"2024-03-02",initial_sync_completed:true}}};
    const key=choices([account],process.env.APP_SECRET!)[0].key;
    const preview=await historyPreview(db,key,[account],"token",historyRange("2024-01-01","2024-03-02","Review"),async()=>Response.json({data:fills,pagination:{total:fills.length,offset:0}}));
    assert.equal(preview.trades.length,2);
    assert.equal((await applyHistory(db,preview.ticket)).count,2);
    assert.deepEqual((await db.query("SELECT portfolio_tag FROM trade_logs ORDER BY portfolio_tag")).rows.map(row=>row.portfolio_tag),["History / Review","History / Review","Live"]);
    assert.deepEqual((await db.query("SELECT value FROM app_settings")).rows[0].value,{portfolios:["Live","History / Review"],defaultPortfolio:"Live"});
    await assert.rejects(applyHistory(db,preview.ticket),/expired/);
  } finally { await db.end(); }
});
