import { createHash, randomUUID } from "node:crypto";
import { demoData, demoHistoryAccounts, demoHistoryActivities, demoHistoryFirst, demoHistoryLast, stages, type Stage } from "./public-journal-demo";
import { historyRange, reconstructHistory, renderHistory, HistoryError, type HistoryRange } from "./snaptrade-history";
import { HISTORICAL_PORTFOLIO_PREFIX } from "./historical-portfolio";
import type { TradeLogEntry } from "./types";

export const demoHistoryCookie = "journal_demo_history";
const limit = 3200;
type Spec = HistoryRange & { account: string; stage: Stage };
type Pending = Spec & { ticket: string; expires: number };
type State = { imports: Spec[]; pending?: Pending };

function spec(value: unknown): Spec {
  if (!value || typeof value !== "object") throw new HistoryError("Choose a demo account and date range.");
  const row = value as Spec;
  if (!demoHistoryAccounts.includes(row.account) || !stages.includes(row.stage)) throw new HistoryError("Choose a demo brokerage account.");
  const range = historyRange(row.start,row.end,row.name);
  if ((range.start && range.start < demoHistoryFirst) || range.end > demoHistoryLast || range.end < demoHistoryFirst) throw new HistoryError("Choose dates within the available sample history.");
  return {...range,account:row.account,stage:row.stage};
}

export function readDemoHistory(value?: string): State {
  if (!value || value.length > limit) return { imports: [] };
  try {
    const state = JSON.parse(Buffer.from(value,"base64url").toString()) as State;
    const imports = state.imports.map(spec);
    const pending = state.pending && state.pending.expires>Date.now() ? {...spec(state.pending),ticket:state.pending.ticket,expires:state.pending.expires} : undefined;
    return {imports,pending};
  } catch { return {imports:[]}; }
}

function encode(state: State) {
  const value = Buffer.from(JSON.stringify(state)).toString("base64url");
  if (value.length>limit) throw new HistoryError("This browser has too many demo portfolios. Reset the demo and try again.");
  return value;
}

function report(value: Spec) {
  const rows = demoHistoryActivities(value.account,value.stage).filter(row=>row.date! <= value.end);
  return {...reconstructHistory(rows,value.account,value),total:rows.length};
}

export function previewDemoHistory(state: State, request: unknown, stage: Stage) {
  const value=spec({...request as object,stage});
  const portfolio=HISTORICAL_PORTFOLIO_PREFIX+value.name;
  if(state.imports.some(p=>p.name.toLowerCase()===value.name.toLowerCase())) throw new HistoryError("That historical portfolio already exists. Choose a different name.");
  const result=report(value);
  const ticket=randomUUID();
  const response=renderHistory({ticket,portfolio,range:value,coverage:{first:demoHistoryFirst,last:demoHistoryLast,initialComplete:true},...result},true);
  return {response,value:encode({...state,pending:result.trades.length ? {...value,ticket,expires:Date.now()+15*60_000} : undefined})};
}

export function applyDemoHistory(state: State, ticket: string) {
  const value=state.pending;
  if(!value || value.ticket!==ticket || value.expires<=Date.now()) throw new HistoryError("Preview expired. Start a new historical import.");
  if(state.imports.some(p=>p.name.toLowerCase()===value.name.toLowerCase())) throw new HistoryError("That historical portfolio already exists.");
  const count=report(value).trades.length;
  if(!count) throw new HistoryError("No complete trades in this date range.");
  return {value:encode({imports:[...state.imports,spec(value)]}),count,portfolio:HISTORICAL_PORTFOLIO_PREFIX+value.name,start:value.start||demoHistoryFirst,end:value.end};
}

export function demoHistoryData(stage: Stage,state: State) {
  const data=demoData(stage);
  const archives=state.imports.flatMap(value=>{
    const portfolioTag=HISTORICAL_PORTFOLIO_PREFIX+value.name;
    return report(value).trades.map((trade):TradeLogEntry=>({
      ...data.trades[0], id:`history-${createHash("sha256").update(value.name).digest("hex").slice(0,16)}-${trade.executions[0].id}`, portfolioTag,
      importSource:"snaptrade-history",importRowKey:trade.executions[0].sourceKey,
      symbol:trade.symbol,side:"LONG",status:trade.status as TradeLogEntry["status"],entryDate:trade.start,exitDate:trade.end,
      openTime:"",closeTime:"",avgEntry:trade.entry,exitPrice:trade.exit,shares:trade.shares,commission:trade.fees,
      pnl:trade.pnl,rMultiple:0,risk:0,stopPrice:0,takeProfitPrice:0,usedMargin:0,returnPercent:trade.percent,
      daysInTrade:Math.floor((Date.parse(trade.end)-Date.parse(trade.start))/86400000),executions:trade.executions,
      setupTags:[],mistakeTags:[],customTags:["Simulated"],manualGrade:"",emotion:"",tradeQuality:"",checklistItems:[],
      notes:"",reviewSections:undefined,screenshots:[],chartLinks:[],hidden:false,groupId:"",groupRole:"none"
    }));
  });
  return {...data,portfolios:[...data.portfolios,...state.imports.map(value=>HISTORICAL_PORTFOLIO_PREFIX+value.name)],trades:[...data.trades,...archives]};
}
