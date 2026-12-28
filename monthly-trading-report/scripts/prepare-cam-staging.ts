import { readFile } from "node:fs/promises";
import { Client } from "pg";

const branch = "codex/cam-journal-trade-rows";
const marker = "cam_staging_fixture_v1";
const productionProject = "oomzkupuddhseewfakyn";

async function prepareCamStaging() {
  if (process.env.CAM_JOURNAL_STAGING !== "true") return;
  if (process.env.VERCEL_ENV !== "preview" || process.env.VERCEL_GIT_COMMIT_REF !== branch) {
    throw new Error("Cam staging initialization requires the Cam branch’s Vercel preview.");
  }
  const connection = process.env.DATABASE_URL;
  if (!connection) throw new Error("Configure the isolated PostgreSQL connection for the Cam branch preview.");
  if (decodeURIComponent(connection).toLowerCase().includes(productionProject)) {
    throw new Error("Cam staging initialization refused the production Supabase project.");
  }

  const url = new URL(connection);
  const ca = process.env.CAM_STAGING_DB_CA;
  const usesSupabase = url.hostname.endsWith(".supabase.com") || url.hostname.endsWith(".supabase.co");
  if (usesSupabase && !ca) throw new Error("Configure the Supabase CA certificate for Cam staging.");
  const client = new Client({
    connectionString: connection,
    ssl: ca ? { ca, rejectUnauthorized: true } : undefined,
    connectionTimeoutMillis: 8_000
  });
  await client.connect();
  try {
    await client.query("begin");
    await client.query("select pg_advisory_xact_lock(hashtext('cam-staging-initialization'))");
    const tables = await client.query<{ table_name: string }>(`
      select table_name from information_schema.tables where table_schema = 'public' and table_type = 'BASE TABLE'
    `);
    const settingsExists = tables.rows.some(table => table.table_name === "app_settings");
    const existingMarker = settingsExists
      ? await client.query("select 1 from public.app_settings where key = $1 and value = 'true'::jsonb", [marker])
      : null;
    if (!existingMarker?.rowCount) {
      if (tables.rows.length) throw new Error("Cam staging initialization requires an empty PostgreSQL database.");
      await client.query(`
        create table public.app_settings (
          key text primary key, value jsonb not null, updated_at timestamptz not null default now()
        );
        create table public.cam_journal_revisions (
          id bigserial primary key, state jsonb not null, reason text not null, created_at timestamptz not null default now()
        );
        alter table public.app_settings enable row level security;
        alter table public.cam_journal_revisions enable row level security;
      `);
      const date = (offset: number) => new Date(Date.now() - offset * 86_400_000).toISOString().slice(0, 10);
      const setup = { id: "staging-breakout", name: "Breakout", description: "Synthetic staging example", screenshots: [] };
      const base = { setup: setup.name, setupId: setup.id, status: "Closed", direction: "Long", entryTime: "10:00:00",
        exitTime: "11:00:00", entry: 100, size: 10, risk: 25, stop: 97.5, grade: "A", screenshots: [] };
      const state = {
        trades: [
          { ...base, id: "staging-alpha", ticker: "SITE", date: date(1), exitDate: date(1), exit: 105,
            pl: 50, portfolioTag: "Staging Swing", notes: "Synthetic trade for testing note edits." },
          { ...base, id: "staging-beta", ticker: "DEMO", date: date(5), exitDate: date(5), exit: 98,
            pl: -20, portfolioTag: "Staging Day", grade: "B", notes: "Synthetic trade for testing filters." }
        ],
        setups: [setup],
        portfolios: [{ id: "staging-swing", name: "Staging Swing" }, { id: "staging-day", name: "Staging Day" }],
        tags: { secondary: [], mistakes: [] },
        monthlyReviews: {},
        watchlistItems: []
      };
      await client.query(`insert into public.app_settings (key, value)
        values ($1, 'true'::jsonb), ('cam_journal_state', $2::jsonb)`, [marker, JSON.stringify(state)]);
    }
    await client.query("commit");

    const migration = await readFile(new URL("../migrations/20261228-cam-trade-rows.sql", import.meta.url), "utf8");
    await client.query(migration);
    const active = await client.query(`
      select value->>'tradeStorage' = 'rows-v1' as active from public.app_settings where key = 'cam_journal_state'
    `);
    if (active.rows[0]?.active !== true) throw new Error("Cam staging trade rows are not active.");
    console.log("Cam staging database is ready.");
  } catch (error) {
    await client.query("rollback");
    throw error;
  } finally {
    await client.end();
  }
}

prepareCamStaging().catch(error => {
  console.error(error instanceof Error ? error.message : "Cam staging setup failed.");
  process.exitCode = 1;
});
