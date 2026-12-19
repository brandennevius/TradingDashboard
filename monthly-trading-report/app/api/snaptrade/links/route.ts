import {schema} from "@/lib/snaptrade-daily";
import {NextRequest,NextResponse} from "next/server";
import {getSessionUser} from "@/lib/auth";
import {getPool} from "@/lib/store";
import {link,prepare} from "@/lib/snaptrade-links";

async function handle(req:NextRequest){
  const user=await getSessionUser();
  const reply=(status:number,data:unknown=null)=>NextResponse.json(data,{status,headers:{"Cache-Control":"private, no-store"}});
  if(user?.id!=="branden" || user.readOnly) return reply(403);
  try {
    const db=getPool();
    if(!db) return reply(503);
    if(req.method==="GET"){
      await prepare(db);
      await schema(db);
      const result=await db.query(`SELECT l.fingerprint AS key,label,portfolio,checked,l.history_first,l.history_last,s.enabled,
        (SELECT max(created) FROM snaptrade_events WHERE fingerprint=l.fingerprint AND kind='Sync') AS success
        FROM snaptrade_branden_links l LEFT JOIN snaptrade_schedule s ON s.fingerprint=l.fingerprint
        WHERE portfolio IS NOT NULL OR checked > now()-interval '15 minutes' ORDER BY label`);
      const batches=(await db.query("SELECT to_regclass('snaptrade_journal_batches') AS tbl")).rows[0].tbl;
      for(const row of result.rows){
        if(!row.portfolio)continue;
        const events=(await db.query("SELECT created,kind,detail FROM snaptrade_events WHERE fingerprint=$1 ORDER BY created DESC LIMIT 20",[row.key])).rows;
        const recent=batches?(await db.query(`SELECT created,undone, array(
            SELECT (t->>'symbol') || ' ' || (e->>'type') || ' ' || (e->>'shares') || ' @ ' || (e->>'price') || ' (' || (e->>'date') || ')'
            FROM jsonb_array_elements(inserted) t CROSS JOIN LATERAL jsonb_array_elements(t->'executions') e
            WHERE NOT EXISTS (SELECT 1 FROM jsonb_array_elements(before_rows) prior
              CROSS JOIN LATERAL jsonb_array_elements(prior->'executions') old_fill
              WHERE prior->>'id'=t->>'id' AND old_fill->>'id'=e->>'id')
          ) AS fills FROM snaptrade_journal_batches WHERE fingerprint=$1 AND portfolio=$2 ORDER BY created DESC LIMIT 20`,[row.key,row.portfolio])).rows:[];
        if(batches){
          const protectedRows=await db.query(`WITH latest AS (
              SELECT DISTINCT ON (original->>'id') original
              FROM snaptrade_journal_batches b CROSS JOIN LATERAL jsonb_array_elements(b.inserted) original
              WHERE b.fingerprint=$1 AND b.portfolio=$2 AND NOT b.undone
              ORDER BY original->>'id', b.created DESC, b.batch DESC
            )
            SELECT original->>'symbol' AS symbol, edits.field, edits.broker, edits.current_value
            FROM latest
            JOIN trade_logs j ON j.id=original->>'id'
            CROSS JOIN LATERAL (VALUES
              ('Entry',original->>'avg_entry',j.avg_entry::text),
              ('Exit',original->>'exit_price',j.exit_price::text),
              ('Quantity',original->>'shares',j.shares::text),
              ('Commission',original->>'commission',j.commission::text)
            ) edits(field,broker,current_value)
            WHERE j.user_id='branden' AND j.portfolio_tag=$2
              AND edits.broker::numeric IS DISTINCT FROM edits.current_value::numeric LIMIT 50`,[row.key,row.portfolio]);
          row.overrides=protectedRows.rows;
        }
        row.history=[...events,...recent.map(b=>({created:b.created,kind:b.undone?"Import undone":"Import",detail:b.fills.join(" · ")}))]
          .sort((a,b)=>+new Date(b.created)-+new Date(a.created));
        row.success=[row.success,recent.find(b=>!b.undone)?.created].filter(Boolean).sort((a,b)=>+new Date(b)-+new Date(a))[0]||null;
      }
      return reply(200,result.rows);
    }
    if(req.headers.get("origin")!==req.nextUrl.origin || !req.headers.get("content-type")?.startsWith("application/json")) return reply(403);
    const {key,portfolio,action}=await req.json();
    if(typeof key!=="string" || typeof portfolio!=="string" || !["link","unlink"].includes(action)) return reply(400);
    if(action==="unlink"){
      await schema(db);
      if((await db.query("SELECT 1 FROM snaptrade_schedule WHERE fingerprint=$1",[key])).rowCount)return reply(409);
    }
    return reply(await link(db,key,portfolio,action==="unlink")?200:409);
  } catch(e) {return reply((e as {code?:string})?.code==="23505"?409:503)}
}
export const GET=handle;
export const POST=handle;
