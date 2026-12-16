import { NextResponse, type NextRequest } from "next/server";

export function middleware(request: NextRequest) {
  if (process.env.JOURNAL_PUBLIC_DEMO !== "1") return NextResponse.next();

  const path = request.nextUrl.pathname;
  if (path === "/api" || path.startsWith("/api/")) {
    const destination = request.nextUrl.clone();
    destination.pathname = "/demo-api/" + path.slice(5);
    return NextResponse.rewrite(destination);
  }
  if (path.startsWith("/demo-api/") || path.startsWith("/journal/branden/")) return NextResponse.next();
  return NextResponse.redirect(new URL("/journal/branden/dashboard", request.url));
}

export const config = { matcher: ["/((?!_next/static|_next/image|icon.svg|favicon.ico).*)"] };
