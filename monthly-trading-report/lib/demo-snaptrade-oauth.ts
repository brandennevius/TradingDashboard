import { collectSandbox, sandboxPortal } from "./demo-sandbox";
import { createHash, createHmac, randomBytes, timingSafeEqual } from "node:crypto";

export const demoOAuthPath = "/api/demo/snaptrade";
export const demoOAuthPage = "/journal/branden/brokerage-demo";
export const demoOAuthCookie = "__Host-demo-snaptrade-oauth";
export const demoOAuthOrigin = "https://monthly-trading-rep-git-115ada-branden-nevius-projects-666c9e97.vercel.app";
export const demoOAuthLifetime = 600;

export function demoOAuthConfig(origin: string) {
  const clientId = process.env.DEMO_SNAPTRADE_CLIENT_ID?.trim();
  const clientSecret = process.env.DEMO_SNAPTRADE_CLIENT_SECRET?.trim();
  if (origin !== demoOAuthOrigin || !clientId || !clientSecret) return null;
  return { clientId, clientSecret, callback: origin + demoOAuthPath + "/callback" };
}

type Config = NonNullable<ReturnType<typeof demoOAuthConfig>>;
type Attempt = { state: string; verifier: string; expiresAt: number };

function sign(payload: string, clientSecret: string) {
  const cookieKey = createHmac("sha256", clientSecret).update("journal-demo/snaptrade/oauth-attempt/v1").digest();
  return createHmac("sha256", cookieKey).update(payload).digest();
}

export function beginDemoOAuth(config: Config, now = Date.now()) {
  const attempt: Attempt = {
    state: randomBytes(32).toString("base64url"),
    verifier: randomBytes(32).toString("base64url"),
    expiresAt: now + demoOAuthLifetime * 1000
  };
  const payload = Buffer.from(JSON.stringify(attempt)).toString("base64url");
  const cookie = payload + "." + sign(payload, config.clientSecret).toString("base64url");
  const url = new URL("https://dashboard.snaptrade.com/oauth/authorize");
  url.search = new URLSearchParams({
    response_type: "code", client_id: config.clientId, redirect_uri: config.callback,
    scope: "read", state: attempt.state, code_challenge_method: "S256",
    code_challenge: createHash("sha256").update(attempt.verifier).digest("base64url")
  }).toString();
  return { url, cookie };
}

function readAttempt(cookie: string, config: Config, now: number): Attempt | null {
  const [payload, signature, ...extra] = cookie.split(".");
  if (!payload || !signature || extra.length || cookie.length > 512) return null;
  const actual = Buffer.from(signature, "base64url");
  const expected = sign(payload, config.clientSecret);
  if (actual.length !== expected.length || !timingSafeEqual(actual, expected)) return null;
  try {
    const attempt = JSON.parse(Buffer.from(payload, "base64url").toString()) as Attempt;
    return attempt.expiresAt > now ? attempt : null;
  } catch {
    return null;
  }
}

export async function completeDemoOAuth(config: Config, params: URLSearchParams, cookie: string, request = fetch, now = Date.now()) {
  const attempt = readAttempt(cookie, config, now);
  if (!attempt || params.getAll("state").length !== 1 || params.get("state") !== attempt.state) return {status:"invalid"};
  if (params.has("error")) return {status:"cancelled"};
  const code = params.get("code");
  if (!code || params.getAll("code").length !== 1) return {status:"invalid"};

  const basicAuth = "Basic " + Buffer.from(config.clientId + ":" + config.clientSecret).toString("base64");
  const tokenResponse = await request("https://api.snaptrade.com/oauth/token/", {
    method: "POST", redirect: "error", cache: "no-store", signal: AbortSignal.timeout(8000),
    headers: { Authorization: basicAuth },
    body: new URLSearchParams({ grant_type: "authorization_code", code, redirect_uri: config.callback, code_verifier: attempt.verifier })
  });
  if (!tokenResponse.ok) {
    const error = (await tokenResponse.json().catch(() => null))?.error;
    if (error === "invalid_client" || tokenResponse.status === 401) return {status:"client"};
    if (error === "invalid_grant") return {status:"grant"};
    return {status:"exchange"};
  }
  const token = await tokenResponse.json();
  try {
    if (typeof token?.access_token !== "string" || !token.access_token) return {status:"missing-token"};
    if (token.scope && token.scope !== "read") return {status:"scope"};
    const dataset = await collectSandbox(token.access_token, request);
    if (dataset.accounts.length) return {status:"verified",dataset};
    const portal = await sandboxPortal(token.access_token, demoOAuthOrigin + demoOAuthPage + "?oauth=connected", request);
    return {status:"connect",portal};

  } finally {
    if (typeof token?.refresh_token === "string" && token.refresh_token) {
      await request("https://api.snaptrade.com/oauth/revoke_token/", {
        method: "POST", redirect: "error", cache: "no-store", signal: AbortSignal.timeout(4000),
        headers: { Authorization: basicAuth },
        body: new URLSearchParams({ token: token.refresh_token, token_type_hint: "refresh_token" })
      }).catch(() => undefined);
    }
  }
}
