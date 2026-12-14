import test from "node:test";
import assert from "node:assert/strict";
import {seal,unseal} from "../lib/snaptrade-daily";

test("saved grants use random authenticated encryption bound to one account",()=>{
  process.env.APP_SECRET="simulated-secret";
  const pair={access:"simulated-access",refresh:"simulated-refresh",expires:100};
  const a=seal("first",pair);
  assert.notEqual(a,seal("first",pair));
  assert.ok(!a.includes(pair.refresh));
  assert.deepEqual(unseal("first",a),pair);
  assert.throws(()=>unseal("second",a));
  const changed=Buffer.from(a,"base64");
  changed[15]^=1;
  assert.throws(()=>unseal("first",changed.toString("base64")));
});

import {enable,sync} from "../lib/snaptrade-daily";
import type {Pool} from "pg";
test("missing refresh token or unlinked grant cannot enable daily imports",async()=>{
  const db={} as Pool;
  const pair={access:"test",refresh:"",expires:1};
  await assert.rejects(enable(db,"key",[],pair),/Grant unavailable/);
  await assert.rejects(enable(db,"key",[],{...pair,refresh:"test"}),/Grant unavailable/);
});
test("disabled schedule cannot fetch broker data",async()=>{
  let called=false;
  const c={query:async()=>({rows:[]}),release(){}};
  const db={connect:async()=>c,query:c.query} as unknown as Pool;
  assert.equal(await sync(db,"key",async()=>{called=true;throw Error()}),false);
  assert.equal(called,false);
});
