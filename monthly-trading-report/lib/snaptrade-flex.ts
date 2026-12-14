import type {TradeLogInput,TradeLogEntry} from "./types";
import {IbkrImportError} from "./ibkr-flex";

export function excludeSnapDuplicates<T extends TradeLogInput>(flex:T[], existing:TradeLogEntry[]){
  const snap=existing.filter(t=>t.importSource==="snaptrade");
  const used=new Set<string>();
  return flex.filter(t=>{
    const overlaps=snap.filter(s=>s.symbol.toUpperCase()===t.symbol.toUpperCase() &&
      (!s.exitDate || s.exitDate>=t.entryDate) && (!t.exitDate || t.exitDate>=s.entryDate));
    if(!overlaps.length)return true;
    const s=overlaps[0];
    const signature=(trade:TradeLogInput)=>(trade.executions||[]).map(e=>
      [e.type,e.date,Number(e.shares),Number(e.price)].join("|")).sort().join(";");
    if(overlaps.length!==1 || used.has(s.id) || !s.executions.length || t.side!==s.side || signature(t)!==signature(s) ||
      Math.abs(Number(t.commission)-Number(s.commission))>0.00005*s.executions.length)
      throw new IbkrImportError("IBKR Flex overlaps a SnapTrade import for "+t.symbol+". Review this trade before importing. No changes saved.");
    used.add(s.id);
    return false;
  });
}
