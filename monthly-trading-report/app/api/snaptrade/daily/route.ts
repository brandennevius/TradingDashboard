import {NextRequest,NextResponse} from "next/server";
import {getSessionUser} from "@/lib/auth";
import {getPool} from "@/lib/store";
import {disable,event,savedPreview,schema} from "@/lib/snaptrade-daily";
import {renderPreview} from "@/lib/snaptrade-preview";
import {settings} from "@/lib/snaptrade-check";

export async function POST(req:NextRequest){
  const user=await getSessionUser();
  const origin=req.nextUrl.origin;
  if(user?.id!=="branden"||user.readOnly||req.headers.get("origin")!==origin)return new Response(null,{status:403});
  const form=await req.formData();
  const key=String(form.get("key")||"");
  const db=getPool();
  if(!db||!/^[a-f0-9]{64}$/.test(key))return new Response(null,{status:400});
  let status="preview-failed";
  try{
    await schema(db);
    if(form.get("action")==="disable"){
      status="disconnect-error";
      await disable(db,key);
      status="disconnected";
    }else{
      const {report}=await savedPreview(db,key);
      return renderPreview(report);
    }
  }catch{
    if(status==="preview-failed")await event(db,key,"Error","Saved preview failed. Check authorization and retry.").catch(()=>{});
  }
  return NextResponse.redirect(new URL(settings+"?snaptrade="+status,origin),303);
}
