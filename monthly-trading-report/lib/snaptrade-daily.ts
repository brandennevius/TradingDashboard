import {createCipheriv,createDecipheriv,hkdfSync,randomBytes,randomUUID} from "node:crypto";
import type {Pool} from "pg";
import {choices} from "./snaptrade-links";
import {preview} from "./snaptrade-preview";
import {apply} from "./snaptrade-apply";

type Pair={access:string;refresh:string;expires:number};
function encryptionKey(){
  const secret=process.env.APP_SECRET;
  if(!secret) throw Error("Configuration");
  return Buffer.from(hkdfSync("sha256",secret,"journal","snaptrade-grants-v1",32));
}
export function seal(key:string,pair:Pair){
  const iv=randomBytes(12),cipher=createCipheriv("aes-256-gcm",encryptionKey(),iv);
  cipher.setAAD(Buffer.from(key));
  const data=Buffer.concat([cipher.update(JSON.stringify(pair)),cipher.final()]);
  return Buffer.concat([iv,cipher.getAuthTag(),data]).toString("base64");
}
export function unseal(key:string,value:string):Pair{
  const raw=Buffer.from(value,"base64");
  const cipher=createDecipheriv("aes-256-gcm",encryptionKey(),raw.subarray(0,12));
  cipher.setAAD(Buffer.from(key));
  cipher.setAuthTag(raw.subarray(12,28));
  return JSON.parse(Buffer.concat([cipher.update(raw.subarray(28)),cipher.final()]).toString());
}
export async function schema(db:Pool){
  await db.query(`CREATE TABLE IF NOT EXISTS snaptrade_schedule(
    fingerprint text PRIMARY KEY REFERENCES snaptrade_branden_links(fingerprint) ON DELETE CASCADE,
    generation text NOT NULL, sealed text NOT NULL, enabled boolean NOT NULL DEFAULT true,
    started timestamptz DEFAULT now());
    ALTER TABLE snaptrade_schedule ENABLE ROW LEVEL SECURITY;
    CREATE TABLE IF NOT EXISTS snaptrade_events(fingerprint text, created timestamptz DEFAULT now(), kind text, detail text);
    ALTER TABLE snaptrade_events ENABLE ROW LEVEL SECURITY;`);
}
export async function event(db:Pool,key:string,kind:string,detail:string){
  await db.query("INSERT INTO snaptrade_events(fingerprint,kind,detail) VALUES($1,$2,$3)",[key,kind,detail]);
}
export async function enable(db:Pool,key:string,accounts:unknown[],pair:Pair){
  if(typeof pair.refresh!=="string" || !pair.refresh || !pair.access || !choices(accounts,process.env.APP_SECRET!).some(a=>a.key===key))throw Error("Grant unavailable");
  await schema(db);
  const saved=await db.query(`INSERT INTO snaptrade_schedule(fingerprint,generation,sealed)
    SELECT fingerprint,$2,$3 FROM snaptrade_branden_links WHERE fingerprint=$1 AND portfolio IS NOT NULL
    ON CONFLICT DO NOTHING`,[key,randomUUID(),seal(key,pair)]);
  if(!saved.rowCount)throw Error("Link unavailable");
  await event(db,key,"Enabled","Daily imports enabled");
}
async function exchange(refresh:string,revoke:boolean,request:typeof fetch){
  const client=process.env.SNAPTRADE_CLIENT_ID?.trim(),secret=process.env.SNAPTRADE_CLIENT_SECRET?.trim();
  if(!client||!secret)throw Error("Configuration");
  return request("https://api.snaptrade.com/oauth/"+(revoke?"revoke_token/":"token/"),{
    method:"POST",redirect:"error",cache:"no-store",signal:AbortSignal.timeout(9000),
    headers:{Authorization:"Basic "+Buffer.from(client+":"+secret).toString("base64")},
    body:revoke?new URLSearchParams({token:refresh,token_type_hint:"refresh_token"}):
      new URLSearchParams({grant_type:"refresh_token",refresh_token:refresh})
  });
}
// Serialize rotation and revocation across serverless workers, committing the new pair before use.
export async function access(db:Pool,key:string,revoke:boolean,request:typeof fetch){
  const c=await db.connect();
  try{
    await c.query("BEGIN");
    const row=(await c.query("SELECT * FROM snaptrade_schedule WHERE fingerprint=$1 FOR UPDATE",[key])).rows[0];
    if(!row||(!row.enabled&&!revoke))throw Error("Disabled");
    let pair=unseal(key,row.sealed);
    if(revoke){
      const response=await exchange(pair.refresh,true,request);
      if(!response.ok)throw Error("Revoke");
      await c.query("DELETE FROM snaptrade_schedule WHERE fingerprint=$1",[key]);
    }else if(pair.expires<Date.now()+120000){
      const res=await exchange(pair.refresh,false,request);
      if(!res.ok)throw Error("Authorization");
      const data=await res.json();
      if(!data.access_token||!data.refresh_token||(data.scope&&data.scope!=="read"))throw Error("Authorization");
      pair={access:data.access_token,refresh:data.refresh_token,expires:Date.now()+1000*(Number(data.expires_in)||0)};
      await c.query("UPDATE snaptrade_schedule SET sealed=$2 WHERE fingerprint=$1",[key,seal(key,pair)]);
    }
    await c.query("COMMIT");
    return {token:pair.access,generation:row.generation as string,started:new Date(row.started).toISOString().slice(0,10)};
  }catch(err){await c.query("ROLLBACK");throw err}finally{c.release()}
}
export async function disable(db:Pool,key:string,request=fetch){
  await db.query("UPDATE snaptrade_schedule SET enabled=false WHERE fingerprint=$1",[key]);
  try{
    await access(db,key,true,request);
    await event(db,key,"Disabled","Saved authorization removed");
  }catch{
    await event(db,key,"Error","Imports paused. Revocation failed. Retry disconnect.");
    throw Error("Revoke");
  }
}
export async function savedPreview(db:Pool,key:string,request=fetch){
  const grant=await access(db,key,false,request);
  const res=await request("https://api.snaptrade.com/accounts/all",{cache:"no-store",redirect:"error",
    signal:AbortSignal.timeout(9000),headers:{Authorization:"Bearer "+grant.token}});
  if(!res.ok)throw Error("Authorization");
  const {results}=await res.json();
  const report=await preview(db,key,results,grant.token,request);
  if(report.error!==undefined)throw Error("Transactions");
  return {report,grant};
}
export async function sync(db:Pool,key:string,request=fetch){
  try{
    const {report,grant}=await savedPreview(db,key,request);
    if(Number(report.total)!==report.items.length)throw Error("Incomplete");
    const today=new Date().toISOString().slice(0,10);
    // Avoid partial current-day activity, pre-enrollment backfills and replaying undone trades.
    const past=(await db.query("SELECT to_regclass('snaptrade_journal_batches') AS tbl")).rows[0].tbl ? (await db.query(`SELECT x->>'symbol' AS symbol,x->>'entry_date' AS day, x->'executions' AS fills, b.undone
      FROM snaptrade_journal_batches b CROSS JOIN LATERAL jsonb_array_elements(b.inserted) x
      WHERE b.fingerprint=$1`,[key])).rows : [];
    const eligible=report.trades.filter(t=>t.start>grant.started && t.start>=report.start && t.executions.every(e=>e.date<today)
      && !past.some(r=>r.symbol===t.symbol && r.day===t.start));
    const updates=report.updates.filter(t=>t.added.every(e=>e.date>grant.started && e.date<today
      && !past.some(r=>r.undone && r.fills.some((fill:{id:string})=>fill.id===e.id))));
    const selection=[...eligible.map(t=>t.symbol),...updates.map(t=>"update:"+t.id)];
    if(selection.length)await apply(db,report.ticket,selection,undefined,grant.generation);
    const review=report.items.filter(i=>i.status!=="Likely match"&&!eligible.some(t=>t.symbol===i.symbol)&&!updates.some(t=>t.symbol===i.symbol && t.added.some(e=>e.date===i.day && e.shares===i.qty && e.price===Number(i.price))));
    await event(db,key,"Sync",eligible.length+" new trades · "+updates.length+" positions updated · "+review.length+" fills for review"+
      (review.length?" ("+[...new Set(review.map(i=>i.symbol))].slice(0,12).join(", ")+")":""));
    return true;
  }catch(e){
    const code=e instanceof Error?e.message:"";
    await event(db,key,"Error",code==="Authorization"?"Authorization failed. Disconnect and enable again.":code==="Incomplete"?"Incomplete broker history. No automatic import.":code==="Transactions"?"Broker transaction request failed.":code==="Stale"?"Journal changed. Retry with a fresh preview.":"Sync failed. Check the account link and retry.");
    return false;
  }
}
