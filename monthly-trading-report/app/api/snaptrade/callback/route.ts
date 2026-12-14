import {remember} from "@/lib/snaptrade-links";
import { NextRequest, NextResponse } from "next/server";
import { getSessionUser } from "@/lib/auth";
import { getPool } from "@/lib/store";
import { attemptCookie, cookiePath, configuration, settings, finishCheck } from "@/lib/snaptrade-check";

export async function GET(req: NextRequest) {
  const user = await getSessionUser();
  const {origin, searchParams} = req.nextUrl;
  let status = "invalid";
  try {
    if (user?.id === "branden" && !user.readOnly) {
      const config = configuration(origin);
      const db = getPool();
      status = config && db ? await finishCheck(db, config, searchParams,
        req.cookies.get(attemptCookie)?.value || "", fetch, rows => remember(db,rows,process.env.APP_SECRET!)) : "unavailable";
    }
  } catch {
    status = "unavailable";
  }
  const response = NextResponse.redirect(new URL(settings + "?snaptrade=" + status, origin), 303);
  response.headers.set("Cache-Control", "no-store");
  response.headers.set("Referrer-Policy", "no-referrer");
  response.cookies.set(attemptCookie, "", {path: cookiePath, maxAge: 0, httpOnly: true, secure: true, sameSite: "lax"});
  return response;
}
