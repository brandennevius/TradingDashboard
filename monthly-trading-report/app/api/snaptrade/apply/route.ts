import {NextRequest,NextResponse} from "next/server";
import {getSessionUser} from "@/lib/auth";
import {getPool} from "@/lib/store";
import {schema,event} from "@/lib/snaptrade-daily";
import {apply,validate} from "@/lib/snaptrade-apply";
import {settings} from "@/lib/snaptrade-check";

export async function POST(req:NextRequest){
  const user=await getSessionUser();
  const origin=req.nextUrl.origin;
  if(user?.id!=="branden"||user.readOnly||req.headers.get("origin")!==origin) return new NextResponse(null,{status:403});
  let target="";
  let status="sync-failed";
  try{
    const form=await req.formData();
    const db=getPool();
    const undo=String(form.get("undo")||"");
    if(undo)status="undo-failed";
    if(db && form.get("confirm")==="yes"){
      target=undo||validate(String(form.get("ticket")||"")).key;
      const count=await apply(db,String(form.get("ticket")||""),form.getAll("symbol").map(String),undo||undefined);
      status=undo?"undone":"imported-"+count;
    }
  }catch{
    const db=getPool();
    if(db && /^[a-f0-9]{64}$/.test(target))await schema(db).then(()=>event(db,target,"Error",status==="undo-failed"?"Undo blocked. Check for edited trades.":"Import failed. Refresh your preview.")).catch(()=>{});
  }
  return NextResponse.redirect(new URL(settings+"?snaptrade="+status,origin),303);
}
