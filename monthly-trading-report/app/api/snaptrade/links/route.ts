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
      const result=await db.query(`SELECT fingerprint AS key,label,portfolio,checked FROM snaptrade_branden_links
        WHERE portfolio IS NOT NULL OR checked > now()-interval '15 minutes' ORDER BY label`);
      return reply(200,result.rows);
    }
    if(req.headers.get("origin")!==req.nextUrl.origin || !req.headers.get("content-type")?.startsWith("application/json")) return reply(403);
    const {key,portfolio,action}=await req.json();
    if(typeof key!=="string" || typeof portfolio!=="string" || !["link","unlink"].includes(action)) return reply(400);
    return reply(await link(db,key,portfolio,action==="unlink")?200:409);
  } catch(e) {return reply((e as {code?:string})?.code==="23505"?409:503)}
}
export const GET=handle;
export const POST=handle;
