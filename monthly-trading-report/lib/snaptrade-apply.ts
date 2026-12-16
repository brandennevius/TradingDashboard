import type {PositionUpdate} from "./snaptrade-position";
import {createHash,createHmac,randomUUID,timingSafeEqual} from "node:crypto";
import type {Pool} from "pg";
import type {TradeExecution} from "./types";
import type {Activity,Journal} from "./snaptrade-preview";

const hash=(value:unknown)=>createHash("sha256").update(JSON.stringify(value)).digest("hex");
const round=(n:number)=>Number(n.toFixed(10));
const norm=(s:string)=>s.trim().toUpperCase().replace(/^#/,"");
export const journalQuery=`SELECT id,symbol,side,status,avg_entry,exit_price,entry_date::text,exit_date::text,
 shares,commission,pnl,return_percent,executions,hidden,group_role,updated_at::text FROM trade_logs WHERE user_id='branden' AND portfolio_tag=$1 ORDER BY id`;

export function activityId(key:string,row:Activity){
  return hash([key,row.transaction_id||[norm(row.instrument?.symbol||""),row.date,row.type,Math.abs(Number(row.units)),Number(row.price)]]);
}

export function proposals(rows:Activity[],items:{status:string}[],journal:Journal[],key:string){
  const groups=new Map<string,number[]>();
  rows.forEach((r,i)=>{
    const symbol=norm(r.instrument?.symbol||"");
    groups.set(symbol,[...(groups.get(symbol)||[]),i]);
  });
  return [...groups].flatMap(([symbol,indices])=>{
    if(!symbol || indices.some(i=>items[i]?.status!=="Unmatched" || rows[i].instrument?.currency!=="USD")) return [];
    const fills=indices.map(i=>rows[i]).sort((a,b)=>a.date!.localeCompare(b.date!));
    const start=fills[0].date!.slice(0,10);
    if(journal.some(t=>norm(t.symbol)===symbol && (!t.exit_date || t.status==="OPEN" || t.exit_date>=start))) return [];
    const executions:TradeExecution[]=[];
    let bought=0,sold=0,cost=0,proceeds=0,fees=0;
    for(const r of fills){
      const date=r.date!.slice(0,10),shares=Math.abs(Number(r.units)),price=Number(r.price),commission=Number(r.fee);
      const buy=r.type==="BUY";
      if(!Number.isFinite(Date.parse(date)) || !Number.isFinite(commission)||commission<0||r.fee==null ||
        (buy && sold>0) || (!buy && (!bought || executions.some(e=>e.type==="ENTRY" && e.date===date)))) return [];
      if(buy){ bought=round(bought+shares); cost+=shares*price; }
      else {sold=round(sold+shares); proceeds+=shares*price;}
      if(sold>bought) return [];
      fees+=commission;
      const id=activityId(key,r);
      if(executions.some(e=>e.id===id)||journal.some(t=>t.executions?.some(e=>e.id===id)))return [];
      executions.push({id,type:buy?"ENTRY":"EXIT",side:"LONG",date,time:"",shares,price,commission,
        source:"snaptrade",sourceKey:"snaptrade:"+id,pnl:buy?0:round((price-cost/bought)*shares-commission-feesForEntry(executions)*shares/bought)});
    }
    if(!bought || (sold && sold!==bought)) return [];
    const pnl=sold?round(proceeds-cost-fees):0;
    return [{symbol,executions,shares:bought,entry:round(cost/bought),exit:sold?round(proceeds/sold):0,
      start,end:sold?executions[executions.length-1].date:"",fees:round(fees),pnl,
      status:!sold?"OPEN":pnl>0?"WIN":pnl<0?"LOSS":"BREAKEVEN",percent:round(pnl/cost*100)}];
  });
}
function feesForEntry(rows:TradeExecution[]){return rows.reduce((n,e)=>n+(e.type==="ENTRY"?e.commission:0),0)}
type Plan={key:string;portfolio:string;version:string;trades:ReturnType<typeof proposals>;updates?:PositionUpdate[];expires:number;batch:string};
function signature(body:string){
  const secret=process.env.APP_SECRET;
  if(!secret)throw Error("No secret");
  return createHmac("sha256",secret).update("snaptrade-insert-v1:"+body).digest();
}
export function issue(key:string,portfolio:string,journal:Journal[],trades:Plan["trades"],updates:PositionUpdate[]=[]){
  const plan:Plan={key,portfolio,version:hash(journal),trades,updates,expires:Date.now()+600000,batch:randomUUID()};
  const body=Buffer.from(JSON.stringify(plan)).toString("base64url");
  return body+"."+signature(body).toString("base64url");
}
export function validate(ticket:string):Plan{
  const [body,sig,extra]=ticket.split(".");
  if(extra!==undefined||!sig||sig.length!==43||!timingSafeEqual(signature(body),Buffer.from(sig,"base64url")))throw Error("Invalid");
  const plan=JSON.parse(Buffer.from(body,"base64url").toString());
  if(plan.expires<=Date.now())throw Error("Expired");
  return plan;
}

export async function apply(db:Pool,ticket:string,selection:string[],undoKey?:string,generation?:string){
  const plan=undoKey?null:validate(ticket);
  const key=undoKey||plan!.key;
  const chosen=plan?.trades.filter(t=>selection.includes(t.symbol))||[];
  const updates=plan?.updates?.filter(t=>selection.includes("update:"+t.id))||[];
  const selected=chosen.length+updates.length;
  if(plan && (!selected||selected!==selection.length))throw Error("Selection");
  const client=await db.connect();
  try{
    await client.query("BEGIN");
    await client.query("SET LOCAL lock_timeout='5s'");
    await client.query("SELECT pg_advisory_xact_lock(hashtext('broker-import-settings'))");
    await client.query(`CREATE TABLE IF NOT EXISTS snaptrade_journal_batches(
      batch text PRIMARY KEY, fingerprint text, portfolio text, created timestamptz DEFAULT now(), undone boolean DEFAULT false,
      before_rows jsonb, inserted jsonb); ALTER TABLE snaptrade_journal_batches ENABLE ROW LEVEL SECURITY`);
    const portfolio=(await client.query("SELECT portfolio FROM snaptrade_branden_links WHERE fingerprint=$1 FOR UPDATE",[key])).rows[0]?.portfolio;
    if(!portfolio || (plan && plan.portfolio!==portfolio))throw Error("Link");
    await client.query("LOCK TABLE trade_logs IN SHARE ROW EXCLUSIVE MODE");
    if(generation && !(await client.query("SELECT 1 FROM snaptrade_schedule WHERE fingerprint=$1 AND generation=$2 AND enabled FOR UPDATE",[key,generation])).rows.length)throw Error("Disabled");
    if(!plan){
      const batch=(await client.query("SELECT batch,inserted,before_rows FROM snaptrade_journal_batches WHERE fingerprint=$1 AND portfolio=$2 AND NOT undone ORDER BY created DESC LIMIT 1 FOR UPDATE",[key,portfolio])).rows[0];
      if(!batch)throw Error("No batch");
      for(const row of batch.inserted){
        const original=batch.before_rows?.find((before:{id:string})=>before.id===row.id);
        if(original){
          const restored=await client.query(`UPDATE trade_logs t SET
            status=b.status, exit_date=b.exit_date, close_time=b.close_time, avg_entry=b.avg_entry, exit_price=b.exit_price,
            shares=b.shares,commission=b.commission,pnl=b.pnl,r_multiple=b.r_multiple,return_percent=b.return_percent,
            days_in_trade=b.days_in_trade,executions=b.executions,updated_at=now()
            FROM jsonb_populate_record(NULL::trade_logs,$3::jsonb) b
            WHERE t.id=$1 AND t.user_id='branden' AND t.portfolio_tag=$2 AND to_jsonb(t)-'updated_at'=$4::jsonb-'updated_at'`,
            [row.id,portfolio,JSON.stringify(original),JSON.stringify(row)]);
          if(restored.rowCount!==1)throw Error("Edited");
          continue;
        }
        const deleted=await client.query(`DELETE FROM trade_logs t WHERE id=$1 AND user_id='branden' AND portfolio_tag=$2 AND import_source='snaptrade' AND to_jsonb(t)-'updated_at'=$3::jsonb-'updated_at'`,[row.id,portfolio,JSON.stringify(row)]);
        if(deleted.rowCount!==1)throw Error("Edited");
      }
      await client.query("UPDATE snaptrade_journal_batches SET undone=true WHERE batch=$1",[batch.batch]);
    }else{
      if(hash((await client.query(journalQuery,[portfolio])).rows)!==plan.version || Date.now()>=plan.expires)throw Error("Stale");
      await client.query(`INSERT INTO snaptrade_journal_batches(batch,fingerprint,portfolio,before_rows)
        SELECT $1,$2,$3,coalesce(jsonb_agg(to_jsonb(t)),'[]'::jsonb) FROM trade_logs t WHERE user_id='branden' AND portfolio_tag=$3`,[plan.batch,key,portfolio]);
      // Original import identities survive manual edits to the visible journal fields.
      const previous=await client.query(`SELECT x->>'symbol' AS symbol,x->>'entry_date' AS day, e->>'id' AS fill
        FROM snaptrade_journal_batches b CROSS JOIN LATERAL jsonb_array_elements(b.inserted) x
        CROSS JOIN LATERAL jsonb_array_elements(x->'executions') e
        WHERE b.fingerprint=$1 AND NOT b.undone`,[key]);
      if(chosen.some(t=>previous.rows.some(r=>(r.symbol===t.symbol && r.day===t.start)||t.executions.some(e=>e.id===r.fill))))throw Error("Previously imported");
      if(updates.some(t=>t.added.some(e=>previous.rows.some(r=>r.fill===e.id))))throw Error("Previously imported");
      const ids:string[]=[];
      for(const t of updates){
        const result=await client.query(`UPDATE trade_logs SET
          status=$3,exit_date=$4,avg_entry=$5,exit_price=$6,shares=$7,commission=$8,pnl=$9,return_percent=$10,
          r_multiple=CASE WHEN risk>0 THEN $9::numeric/risk ELSE 0 END,
          days_in_trade=GREATEST(0,($11::date-entry_date::date)),executions=$12::jsonb,updated_at=now()
          WHERE id=$1 AND user_id='branden' AND portfolio_tag=$2 AND import_source='snaptrade' AND status='OPEN'`,
          [t.id,portfolio,t.status,t.end,t.entry,t.exit,t.shares,t.fees,t.pnl,t.percent,t.end||new Date().toISOString().slice(0,10),JSON.stringify(t.executions)]);
        if(result.rowCount!==1)throw Error("Position changed");
        ids.push(t.id);
      }
      for(const t of chosen){
        const id=randomUUID(); ids.push(id);
        await client.query(`INSERT INTO trade_logs(id,user_id,portfolio_tag,import_source,import_row_key,symbol,side,status,entry_date,exit_date,
          avg_entry,exit_price,shares,commission,pnl,return_percent,days_in_trade,executions)
          VALUES($1,'branden',$2,'snaptrade',$3,$4,'LONG',$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15::jsonb)`,
          [id,portfolio,t.executions[0].sourceKey,t.symbol,t.status,t.start,t.end,t.entry,t.exit,t.shares,t.fees,t.pnl,t.percent,
            Math.max(0,Math.floor((Date.parse(t.end||new Date().toISOString().slice(0,10))-Date.parse(t.start))/86400000)),JSON.stringify(t.executions)]);
      }
      await client.query("UPDATE snaptrade_journal_batches SET inserted=(SELECT jsonb_agg(to_jsonb(t)) FROM trade_logs t WHERE id=ANY($1::text[])) WHERE batch=$2",[ids,plan.batch]);
    }
    await client.query("COMMIT");
    return selected;
  }catch(error){await client.query("ROLLBACK");throw error}
  finally{client.release()}
}
