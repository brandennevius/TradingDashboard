import { createHash } from "node:crypto";

export function privateJsonTag(version: string) {
  return `W/"${createHash("sha256").update(version).digest("hex")}"`;
}

function privateHeaders(tag: string) {
  return new Headers({
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "private, no-cache",
    "Vary": "Cookie",
    "ETag": tag
  });
}

/** Authentication and any resource existence checks must precede revalidation. */
export function privateNotModified(request: Request, tag: string) {
  const matches = request.headers.get("if-none-match")?.split(",").some(value => {
    const candidate = value.trim();
    return candidate === "*" || candidate.replace(/^W\//, "") === tag.replace(/^W\//, "");
  });
  return matches ? new Response(null, { status: 304, headers: privateHeaders(tag) }) : null;
}

export function privateJsonResponse(request: Request, payload: unknown, versionTag?: string) {
  const body = JSON.stringify(payload);
  const tag = versionTag || privateJsonTag(body);
  return privateNotModified(request, tag) || new Response(body, { headers: privateHeaders(tag) });
}
