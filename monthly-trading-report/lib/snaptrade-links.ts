import {createHmac} from "node:crypto";
import type {Pool} from "pg";

export function choices(accounts: unknown[], secret: string) {
  return accounts.flatMap(a => {
    if (!a || typeof a !== "object") return [];
    const {id,masked_account_number,kind,status} = a as Record<string,unknown>;
    if (typeof id !== "string" || !id || (kind && kind !== "investment") || status==="unavailable") return [];
    const suffix = typeof masked_account_number==="string" && masked_account_number.match(/[a-zA-Z0-9]{4}$/)?.[0];
    const key = createHmac("sha256",secret).update("snaptrade:branden:"+id).digest("hex");
    return [{key,label:(suffix ? "Account ••••"+suffix : "Account")+" · ref "+key.slice(0,6)}];
  });
}

export async function prepare(db:Pool) {
  await db.query(`CREATE TABLE IF NOT EXISTS snaptrade_branden_links (
    fingerprint text PRIMARY KEY, label text NOT NULL, portfolio text UNIQUE, checked timestamptz NOT NULL
  ); ALTER TABLE snaptrade_branden_links ENABLE ROW LEVEL SECURITY`);
}
export async function remember(db:Pool, accounts:unknown[], secret:string) {
  await prepare(db);
  const rows=choices(accounts,secret);
  await db.query(`DELETE FROM snaptrade_branden_links WHERE portfolio IS NULL`);
  for (const {key,label} of rows) {
    await db.query(`INSERT INTO snaptrade_branden_links(fingerprint,label,checked) VALUES($1,$2,now())
      ON CONFLICT(fingerprint) DO UPDATE SET label=excluded.label,checked=excluded.checked`,[key,label]);
  }
}
export async function link(db:Pool,key:string,portfolio:string,remove:boolean) {
  if (!portfolio.trim() || /^(all portfolios|demo)$/i.test(portfolio.trim())) return false;
  if (remove) return (await db.query("DELETE FROM snaptrade_branden_links WHERE fingerprint=$1 AND portfolio=$2",[key,portfolio])).rowCount===1;
  const result=await db.query(`WITH current_settings AS (
    SELECT value FROM app_settings WHERE key='branden_portfolio_names' FOR UPDATE
  ) UPDATE snaptrade_branden_links SET portfolio=$2
    WHERE fingerprint=$1 AND portfolio IS NULL AND checked > now()-interval '15 minutes'
    AND EXISTS (SELECT 1 FROM current_settings WHERE (value->'portfolios') ? $2::text)
`,[key,portfolio]);
  return result.rowCount===1;
}
