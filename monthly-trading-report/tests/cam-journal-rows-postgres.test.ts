import assert from "node:assert/strict";
import { randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { Client } from "pg";
import { CamJournalConflict } from "../lib/cam-journal-rows";

const databaseUrl = process.env.BACKUP_TEST_DATABASE_URL;

test("Cam migration preserves trade data and row saves preserve other trades and recovery history", {
  skip: databaseUrl ? false : "Requires isolated local PostgreSQL."
}, async () => {
  const url = new URL(databaseUrl!);
  assert.equal(url.hostname, "localhost");
  assert.match(url.pathname, /^\/trading_dashboard_backup_test(?:_[a-z0-9]+)?$/);
  const schema = `cam_rows_${randomUUID().replaceAll("-", "")}`;
  const admin = new Client({ connectionString: url.toString(), ssl: false });
  await admin.connect();
  const previousUrl = process.env.DATABASE_URL;
  let pool: ReturnType<typeof import("../lib/store")["getPool"]> = null;
  try {
    await admin.query(`create schema ${schema}`);
    url.searchParams.set("options", `-c search_path=${schema}`);
    process.env.DATABASE_URL = url.toString();
    const store = await import("../lib/store");
    pool = store.getPool();
    assert.ok(pool);

    const first = { id: "first", date: "2026-12-01", portfolioTag: "Swing", ticker: "ABC", pl: 50,
      grade: "A", notes: "Keep the review", screenshots: [{ url: "/api/cam-journal/screenshots/first" }], executions: [{ shares: 10 }] };
    const second = { id: "second", date: "2026-12-14", portfolioTag: " Day ", ticker: "XYZ", pl: -15, grade: "B", notes: "Original note" };
    const initial = await store.saveCamJournalState({
      trades: [first, second], setups: [{ id: "setup", name: "Breakout", screenshots: ["setup-chart.png"] }],
      tags: { secondary: ["trend"], mistakes: [] }
    });
    const migration = (await readFile("migrations/20261228-cam-trade-rows.sql", "utf8")).replaceAll("public.", `${schema}.`);
    await pool.query(migration);
    await pool.query(migration);

    const migrated = await store.getCamJournalState();
    const { rowVersion, tradeStorage, ...state } = migrated;
    assert.deepEqual(state, initial);
    assert.equal(tradeStorage, "rows-v1");
    assert.equal(typeof rowVersion, "string");
    const copy = await pool.query("select reason, state from cam_journal_revisions");
    assert.deepEqual(copy.rows, [{ reason: "trade-row-migration", state: initial }]);
    await assert.rejects(pool.query(
      "update app_settings set value = $1::jsonb where key = 'cam_journal_state'",
      [JSON.stringify(initial)]
    ), { code: "23514", constraint: "cam_journal_requires_trade_rows" });

    const dashboard = await store.getCamDashboardState("2026-12-10", "2026-12-14", ["day"]);
    assert.deepEqual(dashboard?.state.trades, [
      { id: second.id, date: second.date, portfolioTag: second.portfolioTag, ticker: second.ticker, pl: second.pl, grade: second.grade }
    ]);
    assert.deepEqual(dashboard?.state.setups, [{ name: "Breakout" }]);

    const readXmin = async () => (await pool!.query("select xmin::text as version from cam_journal_trades where id = 'first'")).rows[0].version;
    const firstRowVersion = await readXmin();
    const updated = { ...second, notes: "Revised note" };
    const patch = { baseVersion: String(rowVersion), upserts: [updated], deletedIds: [] };
    const newVersion = await store.patchCamJournalRows(patch);
    assert.notEqual(newVersion, rowVersion);
    assert.equal(await readXmin(), firstRowVersion);
    assert.deepEqual((await store.getCamJournalState()).trades, [first, updated]);
    await assert.rejects(store.patchCamJournalRows(patch), CamJournalConflict);
    await assert.rejects(store.saveCamJournalState(initial), CamJournalConflict);

    const third = { id: "third", ticker: "DEF" };
    await assert.rejects(store.patchCamJournalRows({
      baseVersion: newVersion, upserts: [third], deletedIds: [], order: ["third"]
    }), CamJournalConflict);
    assert.deepEqual((await store.getCamJournalState()).trades, [first, updated]);
    await store.patchCamJournalRows({
      baseVersion: newVersion, upserts: [third], deletedIds: ["second"], order: ["third", "first"],
      settings: { watchlistItems: [{ id: "watch" }] }
    });
    const saved = await store.getCamJournalState();
    assert.deepEqual(saved.trades, [third, first]);
    assert.deepEqual(saved.watchlistItems, [{ id: "watch" }]);
    assert.equal((await store.snapshotCamJournalState()).created, true);
    const revisions = await pool.query("select reason,state from cam_journal_revisions order by id");
    assert.deepEqual(revisions.rows.map(r => [r.reason, r.state.trades]), [
      ["trade-row-migration", [first, second]], ["save", [first, updated]], ["nightly", [third, first]]
    ]);
    assert(revisions.rows.every(r => !("rowVersion" in r.state)));
  } finally {
    await pool?.end();
    await admin.query(`drop schema ${schema} cascade`);
    await admin.end();
    if (previousUrl === undefined) delete process.env.DATABASE_URL;
    else process.env.DATABASE_URL = previousUrl;
  }
});
