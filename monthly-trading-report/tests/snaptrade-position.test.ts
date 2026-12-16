import assert from "node:assert/strict";
import test from "node:test";
import {activityId, proposals} from "../lib/snaptrade-apply";
import {compare, type Activity, type Journal} from "../lib/snaptrade-preview";
import {positionUpdates} from "../lib/snaptrade-position";

function fill(day:string,type:string,units:string,price:string):Activity {
  return {date:"2026-12-"+day,type,units,price,fee:"0",transaction_id:day+":"+price,
    instrument:{symbol:"BBIO",kind:"stock",currency:"USD"}};
}
const opening=[fill("01","BUY","0.3","90.28"),fill("01","BUY","2","90.04")];
const trade=proposals(opening,compare(opening,[]),[],"key")[0];
const journal:Journal={id:"initial",symbol:"BBIO",side:"LONG",status:"OPEN",avg_entry:String(trade.entry),
  exit_price:"0",shares:"2.3",commission:"0",pnl:"0",return_percent:"0",entry_date:trade.start,
  exit_date:"",hidden:false,group_role:"none",executions:trade.executions};
const add=fill("02","BUY","2","92");
const trim=fill("03","SELL","1","93");
const close=fill("04","SELL","3.3","94");
function plan(newFills:Activity[], entries=[journal], snapshots:Record<string,unknown>[]=[journal]){
  const rows=[...opening,...newFills];
  return positionUpdates(rows,compare(rows,entries),entries,snapshots,row=>activityId("key",row));
}
test("existing long can add, partially exit, and close with fractional shares",()=>{
  const [open]=plan([add]);
  assert.equal(open.shares,4.3);
  assert.equal(open.entry,90.968372093);
  const [partial]=plan([add,trim]);
  assert.equal(partial.status,"OPEN");
  assert.equal(partial.shares,3.3);
  assert.equal(partial.pnl,2.031627907);
  const [closed]=plan([add,trim,close]);
  assert.equal(closed.status,"WIN");
  assert.equal(closed.end,"2026-12-04");
  assert.equal(closed.pnl,12.036);
  assert.equal(closed.executions.length,5);
});
test("overrides, concurrent open trades, unknown IDs and reversals are deferred",()=>{
  assert.deepEqual(plan([add],[{...journal,avg_entry:"91"}]),[]);
  assert.deepEqual(plan([add],[journal,{...journal,id:"other"}]),[]);
  assert.deepEqual(plan([{...add,transaction_id:undefined}]),[]);
  assert.deepEqual(plan([fill("02","SELL","3","95")]),[]);
  assert.deepEqual(plan([fill("01","BUY","1","91")]),[]);
  assert.deepEqual(plan([add], [journal], []),[]);
});
test("already applied fills are not applied again",()=>{
  const [first]=plan([add]);
  const fresh={...journal,avg_entry:String(first.entry),shares:String(first.shares),executions:first.executions};
  assert.deepEqual(plan([add],[fresh],[fresh]),[]);
  assert.equal(plan([add,trim],[fresh],[fresh])[0].added.length,1);
  assert.deepEqual(plan([{...add,price:"93"},trim],[fresh],[fresh]),[]);

});
