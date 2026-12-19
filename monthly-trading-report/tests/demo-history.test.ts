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

test("captured Sandbox snapshot retains actual positions and activities without inventing closed trades", async()=>{
  const {default: captured}=await import("../app/demo/sandbox-snapshot.json");
  const {sandboxJournal,sandboxExposure}=await import("../lib/demo-sandbox");
  const {totals}=await import("../lib/broker-exposure");
  const data=captured as SandboxDataset;
  assert.equal(data.accounts.length,2);
  assert.equal(data.accounts.reduce((n,a)=>n+a.transactions.length,0),35);
  assert.equal(data.accounts.reduce((n,a)=>n+a.positions.results.length,0),12);
  const journal=sandboxJournal(data);
  assert.equal(journal.trades.filter(t=>t.status!=="OPEN").length,0);
  assert.equal(journal.trades.length,11);
  assert.equal(journal.trades.find(t=>t.symbol==="BTC")?.shares,0.25);
  assert.equal(journal.trades.find(t=>t.symbol==="FXAIX")?.shares,120.5432);
  assert.ok(!journal.trades.some(t=>t.symbol==="SPAXX"));
  const eth=journal.trades.find(t=>t.symbol==="ETH")!;
  assert.equal(eth.shares,2.5);
  assert.equal(eth.pnl,100);
  assert.equal(eth.executions.length,2);
  assert.equal(eth.status,"OPEN");
  assert.ok(eth.customTags.includes("Partial exits"));
  assert.equal(eth.entryDate,"2026-11-27");
  assert.ok(sandboxExposure(data,journal.trades).every(row=>row.snapshot?.differences.length===0));
  assert.equal(journal.trades.find(t=>t.symbol==="SPY")?.entryDate,"2026-12-02");
  assert.equal(journal.trades.find(t=>t.symbol==="AAPL")?.entryDate,"");
  const exposure=totals(sandboxExposure(data,journal.trades));
  assert.equal(exposure.equity,105625.85);
  assert.equal(exposure.cash,37500);
  assert.ok(exposure.invested!==null && exposure.invested>0);
});

test("demo portfolio names and links preserve Sandbox account identity and holdings", async()=>{
  const {default: captured}=await import("../app/demo/sandbox-snapshot.json");
  const {readDemoPortfolios, updateDemoPortfolios, mapSandboxPortfolios}=await import("../lib/demo-portfolios");
  const {sandboxJournal, sandboxExposure}=await import("../lib/demo-sandbox");
  const data=captured as SandboxDataset;
  const initial=readDemoPortfolios(undefined,data);
  const renamed=updateDemoPortfolios(initial,{action:"rename",portfolio:"Sandbox account 1",name:"Trading"});
  const loaded=readDemoPortfolios(renamed.value,data);
  assert.equal(loaded.links[0].key,data.accounts[0].key);
  const renamedDataset=mapSandboxPortfolios(data,loaded);
  assert.equal(renamedDataset.accounts[0].name,"Trading");
  assert.equal(data.accounts[0].name,"Sandbox account 1");
  const original=sandboxJournal(data);
  const journal=sandboxJournal(renamedDataset);
  assert.deepEqual(journal.trades.map(t=>t.id),original.trades.map(t=>t.id));
  assert.equal(journal.trades.find(t=>t.symbol==="AAPL")?.portfolioTag,"Trading");
  assert.equal(sandboxExposure(renamedDataset,journal.trades)[0].snapshot?.equity,68851.25);
  assert.throws(()=>updateDemoPortfolios(loaded,{action:"rename",portfolio:"Trading",name:"Sandbox account 2"}));
  assert.throws(()=>updateDemoPortfolios(loaded,{action:"link",key:data.accounts[0].key,name:"Sandbox account 2"}));
  const created=updateDemoPortfolios(loaded,{action:"create",name:"Long term"});
  const linked=updateDemoPortfolios(created.state,{action:"link",key:data.accounts[0].key,name:"Long term"});
  const restored=readDemoPortfolios(linked.value,data);
  assert.equal(restored.links[0].portfolio,"Long term");
  assert.ok(restored.portfolios.includes("Trading"));
  assert.equal(sandboxJournal(mapSandboxPortfolios(data,restored)).trades.find(t=>t.symbol==="AAPL")?.portfolioTag,"Long term");
});

test("linking removes generated Sandbox placeholders and retains explicitly saved portfolios", async()=>{
  const {readDemoPortfolios,updateDemoPortfolios}=await import("../lib/demo-portfolios");
  const initial=readDemoPortfolios(undefined,dataset);
  const created=updateDemoPortfolios(initial,{action:"create",name:"Trading"});
  const selected=updateDemoPortfolios(created.state,{action:"default",name:"Sandbox account 1"});
  const linked=updateDemoPortfolios(selected.state,{action:"link",key:dataset.accounts[0].key,name:"Trading"});
  assert.deepEqual(linked.state.portfolios,["Trading"]);
  assert.equal(linked.state.defaultPortfolio,"Trading");
  assert.equal(linked.state.links[0].portfolio,"Trading");
  const legacy=Buffer.from(JSON.stringify({
    portfolios:["Sandbox account 1","Trading","Long Term IRA"],
    links:[{key:dataset.accounts[0].key,portfolio:"Trading"}],
    defaultPortfolio:"Sandbox account 1"
  })).toString("base64url");
  const migrated=readDemoPortfolios(legacy,dataset);
  assert.deepEqual(migrated.portfolios,["Trading","Long Term IRA"]);
  assert.equal(migrated.defaultPortfolio,"Trading");
  const newManual=updateDemoPortfolios(migrated,{action:"create",name:"Sandbox account 1"});
  assert.ok(readDemoPortfolios(newManual.value,dataset).portfolios.includes("Sandbox account 1"));
});

test("demo history reconstructs complete USD crypto cycles but the private equity importer remains scoped",async()=>{
  const {reconstructHistory,sandboxInvestmentKinds}=await import("../lib/snaptrade-history");
  const crypto=dataset.accounts[0].transactions.map(t=>({...t,instrument:{...t.instrument,symbol:"ETH",kind:"crypto"}}));
  const range={start:"2025-10-01",end:"2025-10-04"};
  assert.equal(reconstructHistory(crypto,"sandbox-1",range).trades.length,0);
  const supported=reconstructHistory(crypto,"sandbox-1",range,sandboxInvestmentKinds);
  assert.equal(supported.trades[0].pnl,4);
  assert.equal(supported.trades[0].symbol,"ETH");
});
