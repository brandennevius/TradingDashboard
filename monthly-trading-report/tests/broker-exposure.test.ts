import test from "node:test";
import assert from "node:assert/strict";
import {snapshot,totals,type BrokerRow} from "../lib/broker-exposure";
const money = {amount:"100",currency:"USD"};
const balances = {net_value:money,cash:[money],buying_power:null,data_freshness:{as_of:new Date().toISOString()}};
const short = {instrument:{kind:"stock",symbol:"ABC"},units:"-2",price:"25",currency:"USD"};
const data = snapshot(balances,{results:[short]},new Map([["ABC",-2]]));
const row:BrokerRow = {snapshot:data,portfolio:"A",authorization:"verified",lastSync:null,failure:null,review:null,pnl:-10};
test("gross exposure includes shorts and checks signed quantities",()=>{
  assert.deepEqual(data.differences,[]);
  assert.equal(totals([row]).exposure,50);
  assert.equal(snapshot(balances,{results:[short]},new Map()).differences.length,1);
});
test("linked portfolios sum P&L and never report partial balances",()=>{
  const all = totals([row,{...row,portfolio:"B",pnl:40}]);
  assert.equal(all.pnl,30);
  assert.equal(all.equity,200);
  assert.equal(all.buyingPower,null);
  assert.equal(totals([row,{...row,snapshot:null}]).sizing,null);
  assert.equal(totals([row]).sizing,100);
  assert.equal(totals([{...row,snapshot:{...data,asOf:"2020-01-01"}}]).sizing,null);
});
test("foreign currency or unsupported positions suppress misleading totals",()=>{
  const cad={...money,currency:"CAD"};
  const result=snapshot({...balances,net_value:cad,cash:[money,cad]},{results:[short,{...short,currency:"CAD"}]},new Map());
  assert.equal(result.invested,null);
  assert.equal(result.cash,null);
  assert.equal(result.equity,null);
  assert.equal(snapshot(balances,{results:[{...short,price:null}]},new Map()).invested,null);
});
