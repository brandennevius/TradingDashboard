import test from "node:test";
import assert from "node:assert/strict";
import { applyDemoHistory, demoHistoryData, previewDemoHistory, readDemoHistory } from "../lib/demo-history";
import { matchesPortfolioScope } from "../lib/historical-portfolio";

test("demo history previews and imports each account in an isolated browser session", async ()=>{
  let state=readDemoHistory();
  const range={account:"SnapTrade Demo",start:"2025-10-01",end:"2026-06-30",name:"IBKR history"};
  const preview=previewDemoHistory(state,range,"open");
  assert.match(await preview.response.text(),/Sample brokerage history/);
  state=readDemoHistory(preview.value);
  assert.equal(demoHistoryData("open",state).portfolios.length,2);
  const imported=applyDemoHistory(state,state.pending!.ticket);
  assert.ok(imported.count>0);
  state=readDemoHistory(imported.value);
  const journal=demoHistoryData("open",state);
  assert.ok(journal.portfolios.includes(imported.portfolio));
  const trades=journal.trades.filter(t=>t.portfolioTag===imported.portfolio);
  assert.equal(trades.length,imported.count);
  assert.ok(trades.every(t=>t.entryDate>=range.start && t.exitDate<=range.end && t.status!=="OPEN"));
  assert.equal(journal.trades.filter(t=>matchesPortfolioScope(t.portfolioTag,"")).length,demoHistoryData("open",readDemoHistory()).trades.length);
  assert.equal(demoHistoryData("closed",state).trades.filter(t=>t.portfolioTag===imported.portfolio).length,imported.count);
  assert.throws(()=>applyDemoHistory(state,"old-ticket"));
  assert.throws(()=>previewDemoHistory(state,range,"open"));
  assert.throws(()=>previewDemoHistory(state,{...range,account:"real-account"},"open"));
  assert.equal(demoHistoryData("open",readDemoHistory()).portfolios.length,2);
});
