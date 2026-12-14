import test from "node:test";
import assert from "node:assert/strict";
import type {Pool} from "pg";
import {preview,compare,renderPreview} from "../lib/snaptrade-preview";
import {choices} from "../lib/snaptrade-links";
const fill={type:"BUY",date:"2026-12-10T19:00:00Z",price:"150",units:"10",fee:"1",instrument:{kind:"stock",symbol:"XYZ"}};
const entry={id:"1",source:"test",sourceKey:"1",side:"LONG" as const,type:"ENTRY" as const,price:150,shares:10,commission:1,pnl:0,date:"2026-12-10",time:"14:00"};
const trade={symbol:"XYZ",side:"LONG",entry_date:entry.date,exit_date:"",avg_entry:"150.25",exit_price:"0",executions:[entry],hidden:false,group_role:"none",notes:"keep",screenshots:["keep"]};
test("manual price remains intact across repeat previews",()=>{
  const before=structuredClone(trade);
  for(let i=0;i<2;i++){
    const [row]=compare([fill],[trade]);
    assert.equal(row.status,"Review");
    assert.match(row.detail,/150.25 retained/);
    assert.equal(row.price,"150");
    assert.deepEqual(trade,before);
  }
});
test("duplicates, ambiguity, groups and unsupported assets stay separate",()=>{
  const base={...trade,avg_entry:"150"};
  assert.deepEqual(compare([fill,fill],[base]).map(r=>r.status),["Likely match","Review"]);
  assert.equal(compare([fill],[base,base])[0].status,"Review");
  assert.equal(compare([fill],[{...base,group_role:"child"}])[0].status,"Review");
  assert.equal(compare([{...fill,instrument:{kind:"option"}}],[])[0].status,"Review");
  assert.equal(compare([fill],[])[0].status,"Unmatched");
  assert.equal(compare([{...fill,type:"SELL",units:"-10"}],[{...base,side:"SHORT"}])[0].status,"Likely match");
});
test("only the selected linked account and portfolio are read",async()=>{
  process.env.APP_SECRET="test-key";
  const accounts=[{id:"account-a"},{id:"account-b"}];
  const key=choices(accounts,"test-key")[1].key;
  const db={query:async(sql:string,args:string[])=>{
    assert.match(sql,/^SELECT/);
    if(sql.includes("trade_logs")){
      assert.deepEqual(args,["My <Portfolio>"]);
      return {rows:[trade]};
    }
    assert.deepEqual(args,[key]);
    return {rows:[{portfolio:"My <Portfolio>"}]};
  }} as unknown as Pool;
  const mock:typeof fetch=async(url,opts)=>{
    assert.equal(new URL(String(url)).pathname,"/accounts/account-b/transactions");
    assert.equal(new Headers(opts?.headers).get("Authorization"),"Bearer test-token");
    return Response.json({data:[fill],pagination:{total:1}});
  };
  await assert.rejects(preview(db,key,[accounts[0]],"test-token",mock));
  const report=await preview(db,key,accounts,"test-token",mock);
  assert.equal(report.error,undefined);
  if(report.error!==undefined) throw Error();
  const html=await renderPreview(report).text();
  assert.match(html,/My &lt;Portfolio&gt;/);
  assert.doesNotMatch(html,/test-token|account-b|keep/);
});
