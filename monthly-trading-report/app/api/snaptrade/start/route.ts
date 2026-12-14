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
      const key = new URLSearchParams(await req.text()).get("preview") || "";
      if (key && !/^[a-f0-9]{64}$/.test(key)) return new NextResponse(null,{status:400});
      const {url, browser} = await startCheck(db, config, key);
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
