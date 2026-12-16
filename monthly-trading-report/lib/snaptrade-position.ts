import type {Activity, Journal} from "./snaptrade-preview";
import type {TradeExecution} from "./types";

export const round = (value: number) => Number(value.toFixed(10));
export const normalizeSymbol = (symbol: string) => symbol.trim().toUpperCase().replace(/^#/, "");

export type PositionUpdate = {
  id: string;
  symbol: string;
  executions: TradeExecution[];
  added: TradeExecution[];
  shares: number;
  entry: number;
  exit: number;
  end: string;
  fees: number;
  pnl: number;
  percent: number;
  status: string;
};

const identityFields = ["symbol", "side", "status", "entry_date", "exit_date"] as const;
const numericFields = ["avg_entry", "exit_price", "shares", "commission", "pnl", "return_percent"] as const;

export function positionUpdates(
  rows: Activity[],
  items: {status: string}[],
  journal: Journal[],
  snapshots: Record<string, unknown>[],
  fillId: (row: Activity) => string,
): PositionUpdate[] {
  const updates: PositionUpdate[] = [];
  // The newest snapshot for each trade is first. Reconstruct cost from the broker fills.
  for (const trade of journal) {
    if (!trade.id || trade.status !== "OPEN" || trade.side !== "LONG" || trade.hidden || trade.group_role !== "none") continue;
    const symbol = normalizeSymbol(trade.symbol);
    const snapshot = snapshots.find(row => row.id === trade.id);
    if (!snapshot || identityFields.some(field => snapshot[field] !== trade[field]) ||
        numericFields.some(field => Number(snapshot[field]) !== Number(trade[field]))) continue;
    if (journal.some(other => other !== trade && normalizeSymbol(other.symbol) === symbol &&
        (!other.exit_date || other.exit_date >= trade.entry_date))) continue;
    const existing = trade.executions;
    if (!existing.length || existing.some((fill, index) => {
      const baseline = (snapshot.executions as TradeExecution[])?.[index];
      return fill.source !== "snaptrade" || !baseline ||
        (["id", "type", "date", "shares", "price", "commission", "pnl"] as const).some(field => fill[field] !== baseline[field]);
    }) || existing.length !== (snapshot.executions as TradeExecution[]).length) continue;

    const lastDay = existing.at(-1)!.date;
    const known = new Map(existing.map(fill => [fill.id,fill]));
    if (rows.some(row => {
      const fill = known.get(fillId(row));
      return fill && (normalizeSymbol(row.instrument?.symbol || "") !== symbol ||
        row.type !== (fill.type === "ENTRY" ? "BUY" : "SELL") || row.date?.slice(0,10) !== fill.date ||
        Math.abs(Number(row.units)) !== fill.shares || Number(row.price) !== fill.price ||
        row.instrument?.currency !== "USD" || !Number.isFinite(Number(row.fee)) ||
        Math.abs(Number(row.fee) - fill.commission) > 0.00005);
    })) continue;
    const pending = rows.map((row, index) => ({row, index})).filter(({row}) =>
      normalizeSymbol(row.instrument?.symbol || "") === symbol && !known.has(fillId(row)));
    if (!pending.length || pending.some(({row, index}) => {
      const day = row.date?.slice(0, 10) || "";
      // Other historical fills may belong to an earlier trade. Same-day fills
      // next to a recorded fill need review because old imports lack exact times.
      if (day < trade.entry_date && items[index].status === "Likely match") return false;
      return items[index].status !== "Unmatched" || day <= lastDay ||
        row.instrument?.currency !== "USD" || !row.transaction_id ||
        row.fee == null || !Number.isFinite(Number(row.fee)) || Number(row.fee) < 0;
    })) continue;
    const incoming = pending.filter(({row}) => row.date!.slice(0,10) >= trade.entry_date)
      .map(({row}) => row).sort((a, b) => a.date!.localeCompare(b.date!));
    if (!incoming.length || new Set(incoming.map(fillId)).size !== incoming.length) continue;
    // With date-only reporting, a day containing both directions is ambiguous.
    if (incoming.some(row => incoming.some(other => other.type !== row.type && other.date!.slice(0,10) === row.date!.slice(0,10)))) continue;

    let shares = 0, basis = 0, entryFees = 0, fees = 0, buys = 0, buyValue = 0, sells = 0, sellValue = 0, pnl = 0;
    function add(fill: TradeExecution) {
      fill.pnl = 0;
      fees += fill.commission;
      if (fill.type === "ENTRY") {
        shares = round(shares + fill.shares);
        basis += fill.shares * fill.price;
        entryFees += fill.commission;
        buys += fill.shares;
        buyValue += fill.shares * fill.price;
      } else {
        if (shares <= 0 || round(shares - fill.shares) < 0) return false;
        const fraction = fill.shares / shares;
        fill.pnl = round(fill.shares * fill.price - fraction * (basis + entryFees) - fill.commission);
        basis *= 1 - fraction;
        entryFees *= 1 - fraction;
        shares = round(shares - fill.shares);
        sells += fill.shares;
        sellValue += fill.shares * fill.price;
        pnl += fill.pnl;
      }
      return true;
    }
    if (!existing.every(fill => add({...fill})) || shares <= 0) continue;
    const added: TradeExecution[] = [];
    for (const row of incoming) {
      if (shares <= 0) break;
      const id = fillId(row);
      const fill: TradeExecution = {id,sourceKey:"snaptrade:"+id,source:"snaptrade",side:"LONG",
        type:row.type==="BUY"?"ENTRY":"EXIT",date:row.date!.slice(0,10),time:"",
        shares:Math.abs(Number(row.units)),price:Number(row.price),commission:Number(row.fee),pnl:0};
      if (!add(fill)) break;
      added.push(fill);
    }
    if (added.length !== incoming.length) continue;
    updates.push({id:trade.id,symbol,added,executions:[...existing,...added],
      shares:shares || round(buys),entry:round(shares ? basis/shares : buyValue/buys),
      exit:sells ? round(sellValue/sells) : 0,end:shares?"":added.at(-1)!.date,
      fees:round(fees),pnl:round(pnl),percent:round(pnl/buyValue*100),
      status:shares?"OPEN":pnl>0?"WIN":pnl<0?"LOSS":"BREAKEVEN"});
  }
  return updates;
}
