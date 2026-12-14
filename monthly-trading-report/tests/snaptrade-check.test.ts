import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";
import { Pool } from "pg";
import { startCheck, finishCheck } from "../lib/snaptrade-check";

const config = {client:"test", secret:"server-only", redirect:"https://example.org/api/snaptrade/callback"};

test("missing or ambiguous state never reaches storage", async () => {
  for (const query of ["code=bad", "state=a&state=b"]) {
    assert.equal(await finishCheck({} as Pool, config, new URLSearchParams(query), "browser"), "invalid");
  }
});

// Optional integration run against a disposable local PostgreSQL socket only.
const socket = process.env.SNAPTRADE_TEST_SOCKET;
function fakePool() {
  const pending = new Map<string,string>();
  return {
    async query(sql:string, args:string[] = []) {
      if (sql.startsWith("INSERT")) pending.set(args[0],args[1]);
      if (sql.startsWith("UPDATE")) pending.clear();
      if (sql.includes("RETURNING") && pending.has(args[0])) {
        const verifier = pending.get(args[0]);
        pending.delete(args[0]);
        return {rows:[{verifier}]};
      }
      return {rows:[]};
    },
    async end() { pending.clear(); }
  } as unknown as Pool;
}

test("read-only PKCE, browser binding, expiry, denial and single use", async () => {
  if (socket) assert.ok(socket?.startsWith("/tmp/snaptest."));
  const db = socket ? new Pool({host:socket, database:"postgres", max:1}) : fakePool();
  try {
    const begin = async () => {
      const {url, browser} = await startCheck(db, config);
      assert.equal(url.searchParams.get("scope"), "read");
      assert.equal(url.searchParams.get("code_challenge_method"), "S256");
      assert.ok(!url.href.includes(config.secret));
      const params = new URLSearchParams({state:url.searchParams.get("state")!,code:"one-time"});
      return {url, params, browser};
    };
    for (const [mode, expected] of Object.entries({
      normal:"verified", empty:"empty", denied:"cancelled", expired:"invalid", failure:"exchange", unavailable:"http-503", malformed:"accounts", missing:"accounts"
    })) {
      const {url, params, browser} = await begin();
      let calls = 0;
      const mock: typeof fetch = async (endpoint, opts) => {
        calls++;
        if (calls === 1) {
          assert.equal(endpoint, "https://api.snaptrade.com/oauth/token/");
          const body = opts?.body as URLSearchParams;
          assert.equal(body.get("redirect_uri"), config.redirect);
          assert.equal(createHash("sha256").update(body.get("code_verifier")!).digest("base64url"),url.searchParams.get("code_challenge"));
          return Response.json({access_token:"test-token"},{status:mode==="failure"?400:200});
        }
        assert.equal(endpoint,"https://api.snaptrade.com/accounts/all");
        assert.equal(new Headers(opts?.headers).get("Authorization"),"Bearer test-token");
        return Response.json(mode==="malformed" ? [] : mode==="missing" ? {} : {results:mode==="empty"?[]:[{id:"demo"}]},{status:mode==="unavailable"?503:200});
      };
      if (mode==="denied") params.set("error","access_denied");
      if (mode==="expired") await db.query("UPDATE snaptrade_check_attempts SET expires=now()-interval '1 minute'");
      assert.equal(await finishCheck(db, config, params, "wrong", mock),"invalid");
      assert.equal(await finishCheck(db, config, params, browser, mock), expected);
      assert.equal(await finishCheck(db, config, params, browser, mock),"invalid");
      assert.equal(calls,mode==="failure"?1:["denied","expired"].includes(mode)?0:2);
    }
  } finally {
    await db.end();
  }
});
