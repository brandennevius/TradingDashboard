import { getSessionUser } from "@/lib/auth";
import { getPool } from "@/lib/store";
import { access } from "@/lib/snaptrade-daily";
import { choices } from "@/lib/snaptrade-links";
import { snapshot, type BrokerRow } from "@/lib/broker-exposure";

export const maxDuration = 60;
export async function GET() {
  const user = await getSessionUser();
  const reply = (data: unknown, status = 200) => Response.json(data, { status, headers: { "Cache-Control": "private, no-store" } });
  if (user?.id !== "branden" || user.readOnly) return reply(null, 403);
  const db = getPool();
  if (!db) return reply(null, 503);
  try {
    const tables = (await db.query("SELECT to_regclass('snaptrade_branden_links') links, to_regclass('snaptrade_schedule') schedule")).rows[0];
    if (!tables.links) return reply([]);
    const links = (await db.query("SELECT fingerprint,portfolio FROM snaptrade_branden_links WHERE portfolio IS NOT NULL ORDER BY portfolio")).rows;
    const rows = await Promise.all(links.map(async ({fingerprint, portfolio}): Promise<BrokerRow> => {
      const trades = (await db.query(`SELECT upper(ltrim(symbol,'#')) symbol, status, side, shares, pnl
        FROM trade_logs WHERE user_id='branden' AND portfolio_tag=$1 AND NOT hidden AND group_role <> 'child'`, [portfolio])).rows;
      const journal = new Map<string,number>();
      for (const trade of trades) {
        if (trade.status !== "OPEN") continue;
        const signed = Number(trade.shares) * (trade.side === "SHORT" ? -1 : 1);
        journal.set(trade.symbol, (journal.get(trade.symbol) || 0) + signed);
      }
      const row: BrokerRow = { portfolio, authorization: "Daily access off", lastSync: null, failure: null, review: null,
        pnl: trades.reduce((sum, trade) => sum + Number(trade.pnl), 0), snapshot: null };
      if (!tables.schedule) return row;
      const events = (await db.query(`SELECT DISTINCT ON (kind) kind,created,detail FROM snaptrade_events
        WHERE fingerprint=$1 AND kind IN ('Sync','Error') ORDER BY kind,created DESC`, [fingerprint])).rows;
      const sync = events.find(event => event.kind === "Sync");
      const error = events.find(event => event.kind === "Error");
      row.lastSync = sync?.created || null;
      if (error) row.failure = new Date(error.created).toISOString() + " · " + error.detail;
      if (sync && /[1-9]\d* fills for review/.test(sync.detail)) row.review = sync.detail;
      const grant = (await db.query("SELECT enabled FROM snaptrade_schedule WHERE fingerprint=$1", [fingerprint])).rows[0];
      if (!grant?.enabled) {
        if (grant) row.authorization = "Paused · retry disconnect";
        return row;
      }
      try {
        const { token } = await access(db, fingerprint, false, fetch);
        async function read(path: string) {
          const response = await fetch("https://api.snaptrade.com/accounts/" + path, {
            headers: { Authorization: "Bearer " + token }, cache: "no-store", redirect: "error", signal: AbortSignal.timeout(9000)
          });
          if (!response.ok) throw Error([401,403].includes(response.status) ? "Authorization" : "Broker");
          return response.json();
        }
        const accounts = await read("all");
        const account = accounts.results.find((a: {id:string}) => choices([a], process.env.APP_SECRET!)[0]?.key === fingerprint);
        if (!account || account.status === "disabled") {
          row.authorization = "Account unavailable · check connection";
          return row;
        }
        const prefix = encodeURIComponent(account.id);
        const [balances, positions] = await Promise.all([read(prefix + "/balances/v2"), read(prefix + "/positions/all")]);
        row.snapshot = snapshot(balances, positions, journal);
        row.authorization = "Read access verified";
      } catch (error) {
        row.authorization = error instanceof Error && error.message === "Authorization" ? "Reauthorization required" : "Broker data unavailable";
      }
      return row;
    }));
    return reply(rows);
  } catch {
    return reply(null, 503);
  }
}
