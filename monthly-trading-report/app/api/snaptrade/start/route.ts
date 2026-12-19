import { historyRange } from "@/lib/snaptrade-history";
import { NextRequest, NextResponse } from "next/server";
import { getSessionUser } from "@/lib/auth";
import { getPool } from "@/lib/store";
import { attemptCookie, cookiePath, configuration, settings, startCheck } from "@/lib/snaptrade-check";

export async function POST(req: NextRequest) {
  const user = await getSessionUser();
  const origin = req.nextUrl.origin;
  if (user?.id !== "branden" || user.readOnly || req.headers.get("origin") !== origin)
    return new NextResponse(null, {status: 403});
  try {
    const config = configuration(origin);
    const db = getPool();
    if (config && db) {
      const form=new URLSearchParams(await req.text());
      const key = form.get("preview") || "";
      const daily=form.get("mode")==="daily";
      const history=form.get("mode")==="history";
      if(daily && (!key || !process.env.CRON_SECRET))throw Error("Unavailable");
      if (key && !/^[a-f0-9]{64}$/.test(key)) return new NextResponse(null,{status:400});
      if(history && !key) return new NextResponse(null,{status:400});
      const suffix=history ? key+".history."+Buffer.from(JSON.stringify(historyRange(form.get("start"),form.get("end"),form.get("name")))).toString("base64url") : daily?key+".daily":key;
      const {url, browser} = await startCheck(db, config, suffix);
      const response = NextResponse.redirect(url, 303);
      response.headers.set("Cache-Control", "no-store");
      response.cookies.set(attemptCookie, browser, {httpOnly: true, secure: true, sameSite: "lax", path: cookiePath, maxAge: 600});
      return response;
    }
  } catch {
    // Do not expose database or OAuth details in responses.
  }
  return NextResponse.redirect(new URL(settings + "?snaptrade=unavailable", origin), 303);
}
