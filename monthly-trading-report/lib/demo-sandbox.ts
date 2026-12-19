import { createHash, createHmac, timingSafeEqual } from "node:crypto";
import { gzipSync, gunzipSync } from "node:zlib";
import type { NextRequest, NextResponse } from "next/server";
import { accountHistory, completedDay } from "./snaptrade-history-coverage";
import { readHistory, reconstructHistory, sandboxInvestmentKinds } from "./snaptrade-history";
import { snapshot, type BrokerRow } from "./broker-exposure";
import type { Activity } from "./snaptrade-preview";
import type { TradeLogEntry } from "./types";
import type { BrokerPortfolioSnapshot } from "./broker-portfolio-snapshot";
import setupTemplates from "@/app/demo/setup-templates.json";
import fixture from "@/app/demo/sandbox-snapshot.json";

export type SandboxAccount = {
  key: string; name: string; coverage: ReturnType<typeof accountHistory>;
  transactions: Activity[]; balances: Parameters<typeof snapshot>[0];
  positions: Omit<Parameters<typeof snapshot>[1],"results"> & {results: (Parameters<typeof snapshot>[1]["results"][number] & {cost_basis?: string | null})[]};
  orders: {symbol:string;status:string;quantity:string|null}[];
};
export type SandboxDataset = { source: "SnapTrade Sandbox"; capturedAt: string; accounts: SandboxAccount[] };
export const emptySandbox: SandboxDataset = { source: "SnapTrade Sandbox",capturedAt:"",accounts:[] };
export const demoDatasetCookie = "__Host-demo-sandbox";
const cookieSize=2800, cookieCount=4;
const text=(v:unknown)=>typeof v==="string"?v:"";
const numberText=(v:unknown)=>v!=null && String(v).trim() && Number.isFinite(Number(v)) ? String(v):null;
const digest=(v:string)=>createHash("sha256").update(v).digest("hex").slice(0,20);

function instrument(input: any) { return {symbol:text(input?.symbol),kind:text(input?.kind),currency:text(input?.currency)}; }
function sanitizeTransaction(row: any): Activity {
  const denomination=row.priced_in?.kind==="cash" ? text(row.priced_in.code) : text(row.instrument?.currency);
  return {transaction_id:row.transaction_id?digest(String(row.transaction_id)):undefined,date:text(row.date),type:text(row.type),units:numberText(row.units)??undefined,price:numberText(row.price)??undefined,fee:numberText(row.fee)??undefined,instrument:{...instrument(row.instrument),currency:denomination}};
}
function money(input:any){ return input && typeof input==="object" ? {currency:text(input.currency),amount:numberText(input.amount)} : null; }
function moneyRows(input:any){ return Array.isArray(input)?input.map(money).filter((v):v is NonNullable<typeof v>=>v!==null):null; }
function cleanBalances(input:any): SandboxAccount["balances"] { return {net_value:money(input?.net_value),cash:moneyRows(input?.cash),buying_power:moneyRows(input?.buying_power),data_freshness:{as_of:text(input?.data_freshness?.as_of)}}; }
function cleanPositions(input:any): SandboxAccount["positions"] {
  if(!Array.isArray(input?.results)) throw Error("Unexpected Sandbox positions response");
  return {results:input.results.map((p:any)=>({instrument:instrument(p.instrument),units:numberText(p.units),price:numberText(p.price),cost_basis:numberText(p.cost_basis),currency:text(p.currency),cash_equivalent:p.cash_equivalent===true})),data_freshness:{as_of:text(input.data_freshness?.as_of)}};
}
async function api(path:string,token:string,request=fetch,init:RequestInit={}) {
  const response=await request("https://api.snaptrade.com/"+path,{...init,headers:{Authorization:"Bearer "+token,...init.headers},cache:"no-store",redirect:"error",signal:AbortSignal.timeout(12000)});
  if(!response.ok)throw Error("SnapTrade request failed ("+response.status+")");
  return response.json();
}

export async function collectSandbox(token:string,request=fetch):Promise<SandboxDataset> {
  const connections=await api("authorizations",token,request);
  if(!Array.isArray(connections))throw Error("Unexpected connection list");
  // Enforce the institution allowlist before retrieving any account data.
  const sandbox=connections.filter(c=>c?.brokerage?.slug==="SANDBOX" && typeof c.id==="string" && !c.disabled);
  const lists=await Promise.all(sandbox.map(c=>api("connections/"+encodeURIComponent(c.id)+"/accounts",token,request)));
  const accounts=lists.flatMap(list=>{if(!Array.isArray(list.results))throw Error("Unexpected Sandbox account list");return list.results;}).filter(a=>a?.kind==="investment" && typeof a.id==="string");
  accounts.sort((a,b)=>String(a.id).localeCompare(String(b.id)));
  const capturedAt=new Date().toISOString();
  const result=await Promise.all(accounts.map(async (a,index):Promise<SandboxAccount>=>{
    const coverage=accountHistory(a),end=coverage.last&&coverage.last<completedDay()?coverage.last:completedDay();
    const prefix="accounts/"+encodeURIComponent(a.id);
    const [transactions,balances,positions,orders]=await Promise.all([readHistory(a.id,token,end,request),api(prefix+"/balances/v2",token,request),api(prefix+"/positions/all",token,request),api(prefix+"/orders/all?state=all",token,request).catch(()=>null)]);
    return {key:"sandbox-"+digest(a.id),name:"Sandbox account "+(index+1),coverage,transactions:transactions.map(sanitizeTransaction),balances:cleanBalances(balances),positions:cleanPositions(positions),orders:(Array.isArray(orders?.results)?orders.results:Array.isArray(orders)?orders:[]).map((o:any)=>({symbol:text(o.legs?.[0]?.instrument?.symbol),status:text(o.status),quantity:numberText(o.legs?.[0]?.quantity)}))};
  }));
  return {source:"SnapTrade Sandbox",capturedAt,accounts:result};
}

export async function sandboxPortal(token:string,redirect:string,request=fetch) {
  const result=await api("snapTrade/login",token,request,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({broker:"SANDBOX",connectionType:"read",immediateRedirect:true,customRedirect:redirect})});
  const url=new URL(result.redirectURI);
  if(url.protocol!=="https:" || !(url.hostname==="snaptrade.com" || url.hostname.endsWith(".snaptrade.com"))) throw Error("Unexpected connection portal URL");
  return url;
}
function sign(value:string,secret:string) { return createHmac("sha256",secret).update("sandbox-dataset-v1:"+value).digest(); }
export function encodeDataset(dataset:SandboxDataset,secret:string) {
  const body=gzipSync(Buffer.from(JSON.stringify(dataset))).toString("base64url");
  const encoded=body+"."+sign(body,secret).toString("base64url");
  if(encoded.length>cookieSize*cookieCount)throw Error("Sandbox dataset exceeds session capacity");
  return encoded.match(new RegExp(`.{1,${cookieSize}}`,"g"))||[];
}
export function decodeDataset(value:string,secret:string):SandboxDataset|null {
  const [body,sig,extra]=value.split(".");
  if(!body||!sig||extra||value.length>cookieSize*cookieCount)return null;
  try {const actual=Buffer.from(sig,"base64url"),expected=sign(body,secret);if(actual.length!==expected.length||!timingSafeEqual(actual,expected))return null;
    const data=JSON.parse(gunzipSync(Buffer.from(body,"base64url"),{maxOutputLength:200000}).toString()) as SandboxDataset;
    return data.source==="SnapTrade Sandbox"&&Array.isArray(data.accounts)?data:null;
  } catch{return null;}
}
export function loadSandbox(request:NextRequest) {
  const secret=process.env.DEMO_SNAPTRADE_CLIENT_SECRET?.trim();
  const packed=Array.from({length:cookieCount},(_,i)=>request.cookies.get(demoDatasetCookie+"-"+i)?.value||"").join("");
  const data=secret&&packed?decodeDataset(packed,secret):null;
  return data || (fixture as SandboxDataset);
}
export function saveSandbox(response:NextResponse,dataset:SandboxDataset,secret:string) {
  const parts=encodeDataset(dataset,secret);
  for(let i=0;i<cookieCount;i++)response.cookies.set(demoDatasetCookie+"-"+i,parts[i]||"",{path:"/",httpOnly:true,secure:true,sameSite:"lax",...(parts[i]?{}:{maxAge:0})});
}

export function sandboxTrade(portfolioTag:string,t:ReturnType<typeof reconstructHistory>["trades"][number],capturedAt:string,identity=portfolioTag):TradeLogEntry {
  return {id:"sb-"+digest(identity+":"+t.executions[0].id),userId:"branden",importSource:"snaptrade",importRowKey:t.executions[0].sourceKey,
    symbol:t.symbol,side:"LONG",status:t.status as TradeLogEntry["status"],entryDate:t.start,exitDate:t.end,openTime:"",closeTime:"",
    avgEntry:t.entry,exitPrice:t.exit,stopPrice:0,takeProfitPrice:0,shares:t.shares,commission:t.fees,usedMargin:0,risk:0,pnl:t.pnl,rMultiple:0,
    returnPercent:t.percent,daysInTrade:Math.max(0,Math.floor((Date.parse(t.end)-Date.parse(t.start))/86400000)),setupTags:[],mistakeTags:[],customTags:["Sandbox"],manualGrade:"",portfolioTag,emotion:"",tradeQuality:"",checklistItems:[],notes:"Imported from SnapTrade Sandbox transaction history.",screenshots:[],chartLinks:[],executions:t.executions,hidden:false,groupId:"",groupRole:"none",createdAt:capturedAt,updatedAt:capturedAt};
}
type OpenCycle = ReturnType<typeof reconstructHistory>["openCycles"] extends Map<string,infer T> ? T : never;
const supportedKind = (kind:string) => (sandboxInvestmentKinds as readonly string[]).includes(kind);
function holdingTrade(account:SandboxAccount,position:SandboxAccount["positions"]["results"][number],capturedAt:string,cycle:OpenCycle|undefined):TradeLogEntry|null {
  const units=Number(position.units),basis=Number(position.cost_basis);
  if(position.cash_equivalent || !supportedKind(position.instrument.kind) || !units || position.cost_basis==null || basis<=0 || position.currency!=="USD" || !position.instrument.symbol)return null;
  const symbol=position.instrument.symbol.toUpperCase();
  // Associate a remaining long lifecycle only when its units and book price match the broker snapshot.
  const matched = cycle && units>0 && Math.abs(cycle.quantity-units)<1e-7 && Math.abs(cycle.remainingBasis-basis)<=0.005 ? cycle : undefined;
  const entryDate=matched?.start||"";
  const executions=matched?.executions||[];
  const partial=executions.some(e=>e.type==="EXIT");
  return {id:"holding-"+digest(account.key+":"+symbol),userId:"branden",importSource:"snaptrade-position",importRowKey:"",
    symbol,side:units>0?"LONG":"SHORT",status:"OPEN",entryDate,exitDate:"",openTime:"",closeTime:"",avgEntry:basis,exitPrice:matched?.exit||0,
    stopPrice:0,takeProfitPrice:0,shares:Math.abs(units),commission:matched?.fees||0,usedMargin:0,risk:0,pnl:matched?.pnl||0,rMultiple:0,returnPercent:matched?.percent||0,daysInTrade:0,
    setupTags:[],mistakeTags:[],customTags:["Sandbox",...(position.instrument.kind==="crypto"?["Crypto"]:position.instrument.kind==="mutualfund"?["Mutual fund"]:[]),...(partial?["Partial exits"]:[])],manualGrade:"",portfolioTag:account.name,emotion:"",tradeQuality:"",checklistItems:[],
    notes:matched?"SnapTrade Sandbox position reconciled with its transaction lifecycle.":"Current SnapTrade Sandbox holding. Complete opening history is unavailable or does not reconcile with the current position.",screenshots:[],chartLinks:[],executions,
    hidden:false,groupId:"",groupRole:"none",createdAt:capturedAt,updatedAt:capturedAt};
}

export function sandboxJournal(dataset:SandboxDataset) {
  const trades=dataset.accounts.flatMap(account=>{
    const history=reconstructHistory(account.transactions,account.key,{start:"",end:completedDay()},sandboxInvestmentKinds);
    const closed=history.trades.map(t=>sandboxTrade(account.name,t,dataset.capturedAt,account.key));
    const holdings=account.positions.results.map(p=>holdingTrade(account,p,dataset.capturedAt,history.openCycles.get(p.instrument.symbol.toUpperCase()))).filter((t):t is TradeLogEntry=>t!==null);
    return [...closed,...holdings];
  });
  const portfolios=dataset.accounts.map(a=>a.name);
  const portfolioMeta=Object.fromEntries(dataset.accounts.flatMap(a=>{
    const equity=a.balances.net_value;
    return equity?.currency==="USD"&&equity.amount!=null ? [[a.name,{currentEquity:Number(equity.amount),statementEquity:Number(equity.amount),equitySource:"SnapTrade Sandbox",equityUpdatedAt:dataset.capturedAt,equityStatementDate:dataset.capturedAt.slice(0,10)}]] : [];
  }));
  const brokerPortfolioSnapshots:BrokerPortfolioSnapshot[]=dataset.accounts.map(a=>({
    userId:"branden",portfolioTag:a.name,coverageDate:dataset.capturedAt.slice(0,10),sourceHash:a.key,sourceFilename:"SnapTrade Sandbox",
    source:"SNAPTRADE_SANDBOX",importedAt:dataset.capturedAt,balance:null,currentEquity:portfolioMeta[a.name]?.currentEquity??null,
    statementEquity:portfolioMeta[a.name]?.currentEquity??null,floatingPnl:null,workingOrders:[],
    openPositions:a.positions.results.filter(p=>!p.cash_equivalent && supportedKind(p.instrument.kind) && p.currency==="USD" && Number(p.units)).map(p=>({
      symbol:p.instrument.symbol.toUpperCase(),side:Number(p.units)>0?"LONG":"SHORT",shares:Math.abs(Number(p.units)),entryDate:"",
      entryPrice:p.cost_basis==null?null:Number(p.cost_basis),currentPrice:p.price==null?null:Number(p.price),usedMargin:null,stopPrice:null,takeProfitPrice:null,floatingPnl:null,commission:null
    }))
  }));
  return {user:{id:"branden",name:"SnapTrade Sandbox",readOnly:true},setupChecklists:setupTemplates,trades,portfolios,defaultPortfolio:"",portfolioMeta,brokerPortfolioSnapshots,equityHistory:brokerPortfolioSnapshots.flatMap(s=>s.currentEquity!=null?[{portfolioTag:s.portfolioTag,date:s.coverageDate,equity:s.currentEquity}]:[]),sandboxRange:{start:dataset.accounts.map(a=>a.coverage.first).filter(Boolean).sort()[0]||"",end:dataset.capturedAt.slice(0,10)}};
}
export function sandboxExposure(dataset:SandboxDataset,trades:TradeLogEntry[]):BrokerRow[] {
  return dataset.accounts.map(a=>{
    const journal=new Map<string,number>();
    for(const trade of trades.filter(t=>t.status==="OPEN"&&t.portfolioTag===a.name))journal.set(trade.symbol,(journal.get(trade.symbol)||0)+trade.shares*(trade.side==="LONG"?1:-1));
    const positions=a.positions.results.filter(p=>!p.cash_equivalent&&p.instrument.kind!=="cash");
    const allPositionsKnown=positions.every(p=>p.currency==="USD"&&p.units!=null&&p.price!=null);
    const invested=allPositionsKnown?positions.reduce((sum,p)=>sum+Math.abs(Number(p.units)*Number(p.price)),0):null;
    const equityPositions={...a.positions,results:a.positions.results.filter(p=>supportedKind(p.instrument.kind))};
    const brokerSnapshot=snapshot(a.balances,equityPositions,journal,sandboxInvestmentKinds);
    return {portfolio:a.name,pnl:trades.filter(t=>t.portfolioTag===a.name).reduce((sum,t)=>sum+t.pnl,0),authorization:"SnapTrade Sandbox · read-only capture",lastSync:dataset.capturedAt||null,failure:null,review:"Open stock, ETF, crypto and mutual fund holdings use the captured position snapshot. Cash equivalents are included in cash balances.",snapshot:{...brokerSnapshot,invested}};
  });
}
