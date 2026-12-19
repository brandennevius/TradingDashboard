import {historyError,historyRange,historyPreview,renderHistory} from "@/lib/snaptrade-history";
import {enable,event,schema} from "@/lib/snaptrade-daily";
import {preview,renderPreview} from "@/lib/snaptrade-preview";
import {remember} from "@/lib/snaptrade-links";
import { NextRequest, NextResponse } from "next/server";
import { getSessionUser } from "@/lib/auth";
import { getPool } from "@/lib/store";
import { attemptCookie, cookiePath, configuration, settings, finishCheck } from "@/lib/snaptrade-check";

export const maxDuration = 90;

export async function GET(req: NextRequest) {
  const user = await getSessionUser();
  const {origin, searchParams} = req.nextUrl;
  const browser=req.cookies.get(attemptCookie)?.value || "";
  const key=browser.split(".")[1];
  let page:Response | undefined;
  let failure="";
  let status = "invalid";
  try {
    if (user?.id === "branden" && !user.readOnly) {
      const config = configuration(origin);
      const db = getPool();
      status = config && db ? await finishCheck(db, config, searchParams,
        browser, fetch, async (rows,token,refresh,expires) => {
          if(key && browser.split(".")[2]==="history"){
            try {
              const input=JSON.parse(Buffer.from(browser.split(".")[3]||"","base64url").toString());
              const range=historyRange(input.start,input.end,input.name);
              page=renderHistory(await historyPreview(db,key,rows,token,range));
            } catch(error) { page=historyError(error); }
            return;
          }
          if(key && browser.split(".")[2]==="daily"){
            try{await enable(db,key,rows,{access:token,refresh,expires});failure="enabled"}
            catch{failure="enable-failed"}
            return;
          }
          if(!key) return remember(db,rows,process.env.APP_SECRET!);
          try {
            const report=await preview(db,key,rows,token);
            if(report.error!==undefined) failure=report.error;
            else page=renderPreview(report);
          } catch { failure="preview-failed"; }
        }) : "unavailable";
    }
  } catch {
    status = "unavailable";
  }
  if(page){
    const result=page as Response;
    result.headers.append("Set-Cookie",attemptCookie+"=; Path="+cookiePath+"; Max-Age=0; Secure; HttpOnly; SameSite=Lax");
    return result;
  }
  if(failure) status=failure;
  if(key && user?.id==="branden" && !user.readOnly && !["enabled","cancelled","invalid"].includes(status)){
    const db=getPool();
    if(db) await schema(db).then(()=>event(db,key,"Error","Authorization or preview failed: "+status)).catch(()=>{});
  }
  const response = NextResponse.redirect(new URL(settings + "?snaptrade=" + status, origin), 303);
  response.headers.set("Cache-Control", "no-store");
  response.headers.set("Referrer-Policy", "no-referrer");
  response.cookies.set(attemptCookie, "", {path: cookiePath, maxAge: 0, httpOnly: true, secure: true, sameSite: "lax"});
  return response;
}
