import {getPool} from "@/lib/store";
import {sync} from "@/lib/snaptrade-daily";
export const maxDuration=60;
export const dynamic="force-dynamic";
export async function GET(req:Request){
  if(!process.env.CRON_SECRET||req.headers.get("authorization")!=="Bearer "+process.env.CRON_SECRET)return new Response(null,{status:401});
  const db=getPool();
  if(!db)return new Response(null,{status:503});
  if(!(await db.query("SELECT to_regclass('snaptrade_schedule') AS tbl")).rows[0].tbl)return Response.json({processed:0});
  const keys=(await db.query("SELECT fingerprint FROM snaptrade_schedule WHERE enabled")).rows;
  const results=await Promise.allSettled(keys.map(row=>sync(db,row.fingerprint)));
  return Response.json({processed:results.length},{status:results.every(r=>r.status==="fulfilled"&&r.value)?200:502});
}
