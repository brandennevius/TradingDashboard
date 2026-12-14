import {NextRequest,NextResponse} from "next/server";
import {getSessionUser} from "@/lib/auth";
import {getPool} from "@/lib/store";
import {apply} from "@/lib/snaptrade-apply";
import {settings} from "@/lib/snaptrade-check";

export async function POST(req:NextRequest){
  const user=await getSessionUser();
  const origin=req.nextUrl.origin;
  if(user?.id!=="branden"||user.readOnly||req.headers.get("origin")!==origin) return new NextResponse(null,{status:403});
  let status="sync-failed";
  try{
    const form=await req.formData();
    const db=getPool();
    const undo=String(form.get("undo")||"");
    if(undo)status="undo-failed";
    if(db && form.get("confirm")==="yes"){
      const count=await apply(db,String(form.get("ticket")||""),form.getAll("symbol").map(String),undo||undefined);
      status=undo?"undone":"imported-"+count;
    }
  }catch{ /* A failed transaction rolls back as a unit. */ }
  return NextResponse.redirect(new URL(settings+"?snaptrade="+status,origin),303);
}
