import { randomUUID } from "node:crypto";
import { sandboxJournal, sandboxTrade, type SandboxDataset } from "./demo-sandbox";
import { historyRange, reconstructHistory, sandboxInvestmentKinds, renderHistory, HistoryError, type HistoryRange } from "./snaptrade-history";
import { HISTORICAL_PORTFOLIO_PREFIX } from "./historical-portfolio";
import type { TradeLogEntry } from "./types";

export const demoHistoryCookie = "journal_demo_history";
const limit = 3200;
type Spec = HistoryRange & { account: string };
type Pending = Spec & { ticket: string; expires: number };
type State = { imports: Spec[]; pending?: Pending };

function spec(value: unknown, dataset: SandboxDataset): Spec {
  if (!value || typeof value !== "object") throw new HistoryError("Choose a demo account and date range.");
  const row = value as Spec;
  const account = dataset.accounts.find(a=>a.key===row.account);
  if (!account) throw new HistoryError("Choose a SnapTrade Sandbox account.");
  if (!account.coverage.initialComplete) throw new HistoryError("SnapTrade is still loading this account’s initial history.");
  const range = historyRange(row.start,row.end,row.name);
  const {first,last}=account.coverage;
  if ((range.start && first && range.start < first) || (last && range.end > last) || (first && range.end < first)) throw new HistoryError("Choose dates within available Sandbox history.");
  return {...range,account:row.account};
}

export function readDemoHistory(value: string | undefined, dataset: SandboxDataset): State {
  if (!value || value.length > limit) return { imports: [] };
  try {
    const state = JSON.parse(Buffer.from(value,"base64url").toString()) as State;
    const imports = state.imports.map(value=>spec(value,dataset));
    const pending = state.pending && state.pending.expires>Date.now() ? {...spec(state.pending,dataset),ticket:state.pending.ticket,expires:state.pending.expires} : undefined;
    return {imports,pending};
  } catch { return {imports:[]}; }
}

function encode(state: State) {
  const value = Buffer.from(JSON.stringify(state)).toString("base64url");
  if (value.length>limit) throw new HistoryError("This browser has too many demo portfolios. Reset the demo and try again.");
  return value;
}

function report(value: Spec, dataset: SandboxDataset) {
  const rows = (dataset.accounts.find(a=>a.key===value.account)?.transactions || []).filter(row=>row.date && row.date.slice(0,10)<=value.end);
  return {...reconstructHistory(rows,value.account,value,sandboxInvestmentKinds),total:rows.length,activity:rows};
}

export function previewDemoHistory(state: State, request: unknown, dataset: SandboxDataset) {
  const value=spec(request,dataset);
  const portfolio=HISTORICAL_PORTFOLIO_PREFIX+value.name;
  if(state.imports.some(p=>p.name.toLowerCase()===value.name.toLowerCase())) throw new HistoryError("That historical portfolio already exists. Choose a different name.");
  const result=report(value,dataset);
  const ticket=randomUUID();
  const response=renderHistory({ticket,portfolio,range:value,coverage:dataset.accounts.find(a=>a.key===value.account)!.coverage,...result},true,result.activity);
  return {response,value:encode({...state,pending:result.trades.length ? {...value,ticket,expires:Date.now()+15*60_000} : undefined})};
}

export function applyDemoHistory(state: State, ticket: string, dataset: SandboxDataset) {
  const value=state.pending;
  if(!value || value.ticket!==ticket || value.expires<=Date.now()) throw new HistoryError("Preview expired. Start a new historical import.");
  if(state.imports.some(p=>p.name.toLowerCase()===value.name.toLowerCase())) throw new HistoryError("That historical portfolio already exists.");
  const count=report(value,dataset).trades.length;
  if(!count) throw new HistoryError("No complete trades in this date range.");
  return {value:encode({imports:[...state.imports,spec(value,dataset)]}),count,portfolio:HISTORICAL_PORTFOLIO_PREFIX+value.name,start:value.start||dataset.accounts.find(a=>a.key===value.account)!.coverage.first,end:value.end};
}

export function demoHistoryData(dataset: SandboxDataset,state: State) {
  const data=sandboxJournal(dataset);
  const archives=state.imports.flatMap(value=>{
    const portfolioTag=HISTORICAL_PORTFOLIO_PREFIX+value.name;
    return report(value,dataset).trades.map((trade):TradeLogEntry=>({
      ...sandboxTrade(portfolioTag,trade,dataset.capturedAt),importSource:"snaptrade-history"
    }));
  });
  return {...data,portfolios:[...data.portfolios,...state.imports.map(value=>HISTORICAL_PORTFOLIO_PREFIX+value.name)],trades:[...data.trades,...archives]};
}
