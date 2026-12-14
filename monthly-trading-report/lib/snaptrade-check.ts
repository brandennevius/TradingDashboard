import { createHash, randomBytes } from "node:crypto";
import type { Pool } from "pg";

const random = () => randomBytes(32).toString("base64url");
const hash = (value: string) => createHash("sha256").update(value).digest("base64url");
export const attemptCookie = "snaptrade_attempt";
export const cookiePath = "/api/snaptrade";
export const settings = "/journal/branden/settings";

export function configuration(origin: string) {
  const client = process.env.SNAPTRADE_CLIENT_ID?.trim();
  const secret = process.env.SNAPTRADE_CLIENT_SECRET?.trim();
  const redirect = process.env.SNAPTRADE_REDIRECT_URI?.trim();
  if (!client || !secret || redirect !== origin + cookiePath + "/callback" ||
      !process.env.APP_SECRET || !origin.startsWith("https://")) return null;
  return {client, secret, redirect};
}
type Config = NonNullable<ReturnType<typeof configuration>>;

export async function startCheck(db: Pool, config: Config, previewKey = "") {
  const state = random(), verifier = random(), browser = random() + (previewKey ? "." + previewKey : "");
  // The browser holds only an opaque nonce. Each callback must also have an owner session.
  await db.query(`CREATE TABLE IF NOT EXISTS snaptrade_check_attempts (
    digest text PRIMARY KEY, verifier text NOT NULL, expires timestamptz NOT NULL
  )`);
  await db.query("DELETE FROM snaptrade_check_attempts WHERE expires <= now()");
  await db.query("INSERT INTO snaptrade_check_attempts (digest,verifier,expires) VALUES ($1,$2,now()+interval '10 minutes')",
    [hash(state + "." + browser), verifier]);
  const url = new URL("https://dashboard.snaptrade.com/oauth/authorize");
  url.search = new URLSearchParams({
    response_type: "code", client_id: config.client, redirect_uri: config.redirect,
    scope: "read", state, code_challenge: hash(verifier), code_challenge_method: "S256"
  }).toString();
  return {url, browser};
}

export async function finishCheck(db: Pool, config: Config, params: URLSearchParams, browser: string, request = fetch, onAccounts?: (rows:unknown[], token:string, refresh:string,expires:number)=>Promise<void>) {
  const state = params.get("state");
  if (!browser || !state || params.getAll("state").length !== 1) return "invalid";
  const result = await db.query(
    "DELETE FROM snaptrade_check_attempts WHERE digest=$1 AND expires > now() RETURNING verifier",
    [hash(state + "." + browser)]);
  const verifier = result.rows[0]?.verifier;
  if (!verifier) return "invalid";
  if (params.has("error")) return "cancelled";
  const code = params.get("code");
  if (!code || params.getAll("code").length !== 1) return "invalid";
  const credentials = Buffer.from(config.client + ":" + config.secret).toString("base64");
  const token = await request("https://api.snaptrade.com/oauth/token/", {
    method: "POST", redirect: "error", cache: "no-store", signal: AbortSignal.timeout(10000),
    headers: {Authorization: "Basic " + credentials},
    body: new URLSearchParams({grant_type: "authorization_code", code, redirect_uri: config.redirect, code_verifier: verifier})
  });
  if (!token.ok) return "exchange";
  const { access_token, scope, refresh_token, expires_in } = await token.json();
  if (!access_token || typeof access_token !== "string" || (scope && scope !== "read")) return "exchange";
  const accounts = await request("https://api.snaptrade.com/accounts/all", {
    headers: {Authorization: "Bearer " + access_token}, redirect: "error", cache: "no-store",
    signal: AbortSignal.timeout(10000)
  });
  if (!accounts.ok) return "http-" + accounts.status;
  const data = (await accounts.json().catch(() => null))?.results;
  if (!Array.isArray(data)) return "accounts";
  if (onAccounts) await onAccounts(data, access_token,refresh_token,Date.now()+1000*(Number(expires_in)||0));
  return data.length ? "verified" : "empty";
}
