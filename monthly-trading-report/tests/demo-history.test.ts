import test from "node:test";
import assert from "node:assert/strict";
import { applyDemoHistory, demoHistoryData, previewDemoHistory, readDemoHistory } from "../lib/demo-history";
import { encodeDataset, decodeDataset, type SandboxDataset } from "../lib/demo-sandbox";
import { matchesPortfolioScope } from "../lib/historical-portfolio";

const dataset:SandboxDataset={source:"SnapTrade Sandbox",capturedAt:"2025-10-05T00:00:00Z",accounts:[{
  key:"sandbox-1",name:"Sandbox account 1",coverage:{first:"2025-10-01",last:"2025-10-04",initialComplete:true},
  transactions:[{transaction_id:"a",type:"BUY",date:"2025-10-01",units:"2",price:"10",fee:"0",instrument:{symbol:"XYZ",kind:"stock",currency:"USD"}},{transaction_id:"b",type:"SELL",date:"2025-10-03",units:"2",price:"12",fee:"0",instrument:{symbol:"XYZ",kind:"stock",currency:"USD"}}],
  balances:{net_value:null,cash:null,buying_power:null},positions:{results:[]},orders:[]
}]};

test("Sandbox history imports the captured transactions into a separate portfolio",async()=>{
  let state=readDemoHistory(undefined,dataset);
  const range={account:"sandbox-1",start:"2025-10-01",end:"2025-10-04",name:"Sandbox history"};
  const preview=previewDemoHistory(state,range,dataset);
  assert.match(await preview.response.text(),/SnapTrade Sandbox transaction history/);
  state=readDemoHistory(preview.value,dataset);
  const imported=applyDemoHistory(state,state.pending!.ticket,dataset);
  assert.equal(imported.count,1);
  state=readDemoHistory(imported.value,dataset);
  const journal=demoHistoryData(dataset,state);
  assert.ok(journal.portfolios.includes(imported.portfolio));
  assert.equal(journal.trades.filter(t=>t.portfolioTag===imported.portfolio)[0].pnl,4);
  assert.equal(journal.trades.filter(t=>matchesPortfolioScope(t.portfolioTag,"")).length,1);
  assert.throws(()=>applyDemoHistory(state,"old-ticket",dataset));
  assert.throws(()=>previewDemoHistory(state,{...range,account:"real-account"},dataset));
});

test("Sandbox snapshot requires a valid signature",()=>{
  const packed=encodeDataset(dataset,"secret").join("");
  assert.deepEqual(decodeDataset(packed,"secret"),dataset);
  assert.equal(decodeDataset(packed,"wrong"),null);
});
