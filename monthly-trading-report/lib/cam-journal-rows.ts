import type { PoolClient } from "pg";

export const camRowStateSql = `value || jsonb_build_object('trades', (
  select coalesce(jsonb_agg(trade order by position, id), '[]'::jsonb) from cam_journal_trades
))`;

const settingsFields = ["setups", "portfolios", "tags", "monthlyReviews", "watchlistItems"] as const;
type CamTradeRow = Record<string, unknown> & { id: string };
export type CamJournalPatch = {
  baseVersion: string;
  upserts: CamTradeRow[];
  deletedIds: string[];
  order?: string[];
  settings?: Record<string, unknown>;
};

export class CamJournalConflict extends Error {}

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function isId(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

export function parseCamJournalPatch(value: unknown): CamJournalPatch | null {
  if (!isRecord(value) || !isId(value.baseVersion) || !Array.isArray(value.upserts) || !Array.isArray(value.deletedIds)) return null;
  const trades = value.upserts;
  const deleted = value.deletedIds;
  if (!trades.every((trade): trade is CamTradeRow => isRecord(trade) && isId(trade.id)) || !deleted.every(isId)) return null;
  if (new Set([...trades.map(trade => trade.id), ...deleted]).size !== trades.length + deleted.length) return null;

  const order = value.order;
  if (order !== undefined && (!Array.isArray(order) || !order.every(isId) || new Set(order).size !== order.length)) return null;
  if (deleted.length && order === undefined) return null;

  const settings = value.settings;
  if (settings !== undefined && (!isRecord(settings) ||
    Object.keys(settings).some(key => !settingsFields.some(field => field === key)) ||
    ["setups", "portfolios", "watchlistItems"].some(key => key in settings && !Array.isArray(settings[key])) ||
    ["tags", "monthlyReviews"].some(key => key in settings && !isRecord(settings[key])))) return null;
  return { baseVersion: value.baseVersion, upserts: trades, deletedIds: deleted, order, settings };
}

export async function applyCamTradeRows(client: PoolClient, patch: CamJournalPatch) {
  if (patch.deletedIds.length) {
    await client.query("delete from cam_journal_trades where id = any($1::text[])", [patch.deletedIds]);
  }
  if (patch.upserts.length) {
    const updates = JSON.stringify(patch.upserts);
    if (patch.order) {
      await client.query(`
        insert into cam_journal_trades (id, position, trade)
        select trade->>'id', 0, trade from jsonb_array_elements($1::jsonb) as items(trade)
        on conflict (id) do update set trade = excluded.trade
        where cam_journal_trades.trade is distinct from excluded.trade
      `, [updates]);
    } else {
      const result = await client.query(`
        update cam_journal_trades set trade = items.trade
        from jsonb_array_elements($1::jsonb) as items(trade)
        where cam_journal_trades.id = items.trade->>'id'
      `, [updates]);
      if (result.rowCount !== patch.upserts.length) throw new CamJournalConflict("Trade list changed. Reload Cam’s journal before saving.");
    }
  }
  if (patch.order) {
    const order = await client.query(`
      select count(*)::int as total, count(*) filter (where id = any($1::text[]))::int as matched
      from cam_journal_trades
    `, [patch.order]);
    const { total, matched } = order.rows[0];
    if (total !== patch.order.length || matched !== total) throw new CamJournalConflict("Trade order changed. Reload Cam’s journal before saving.");
    await client.query(`
      update cam_journal_trades set position = items.ordinality
      from unnest($1::text[]) with ordinality as items(id, ordinality)
      where cam_journal_trades.id = items.id and position is distinct from items.ordinality
    `, [patch.order]);
  }
}
