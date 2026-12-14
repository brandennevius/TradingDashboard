import test from "node:test";
import assert from "node:assert/strict";
import {proposals,issue,validate} from "../lib/snaptrade-apply";
import {compare,renderPreview} from "../lib/snaptrade-preview";
import {excludeSnapDuplicates} from "../lib/snaptrade-flex";
import type {TradeLogEntry} from "../lib/types";
function row(symbol:string,date:string,units:string,price:string,fee="0"){
  return {instrument:{symbol,currency:"USD",kind:"stock"},type:Number(units)>0?"BUY":"SELL",date:"2026-01-"+date,price,units,fee};
}
const rows=[row("AAA","11","0.3","90.28"),row("AAA","11","2","90.04"),row("BBB","10","-2","103.9586","0.0043"),row("BBB","04","2","108.6")];
const items=compare(rows,[]);
const trades=proposals(rows,items,[],"test");
test("fractional long and closed long retain component fills",()=>{
  assert.equal(trades.length,2);
  assert.equal(trades[0].entry,90.0713043478);
  assert.equal(trades[0].shares,2.3);
  assert.equal(trades[1].pnl,-9.2871);
  assert.equal(trades[1].status,"LOSS");
  assert.equal(trades[1].executions.length,2);
});
test("a sale alone, partial exit and ambiguous rows cannot be applied",()=>{
  for(const subset of [[rows[2]],[rows[3],{...rows[2],units:"-1"}],[rows[0],rows[0]]])
    assert.deepEqual(proposals(subset,compare(subset,[]),[],"test"),[]);
});
test("fees rounded to 4 places do not trigger a new trade",()=>{
  const t=trades[1];
  const journal={...t,side:"LONG",avg_entry:"108.6",entry_date:t.start,exit_date:t.end,exit_price:"103.9586",hidden:false,group_role:"none",executions:t.executions.map(e=>({...e,commission:e.type==="EXIT"?0.00433398:0}))};
  const matched=compare(rows,[journal]);
  assert.equal(matched[2].status,"Likely match");
  assert.equal(proposals(rows,matched,[journal],"test").length,1);
});
test("only signed proposals can be applied and selection starts empty",async()=>{
  process.env.APP_SECRET="test";
  const ticket=issue("test","sample",[],trades);
  assert.equal(validate(ticket).trades.length,2);
  assert.throws(()=>validate("x"+ticket));
  const page=await renderPreview({portfolio:"Test",items,ticket,trades,start:"day",end:"day"}).text();
  assert.match(page,/Apply Sync/);
  assert.doesNotMatch(page,/ checked/);
});
test("Flex skips equivalent fills and refuses changed overlapping executions",()=>{
  const t=trades[1];
  const trade={id:"test",symbol:"BBB",importSource:"snaptrade",entryDate:t.start,exitDate:t.end,side:"LONG",commission:t.fees,executions:t.executions} as TradeLogEntry;
  assert.deepEqual(excludeSnapDuplicates([trade],[trade]),[]);
  assert.throws(()=>excludeSnapDuplicates([{...trade,executions:[t.executions[0]]}],[trade]));
});
