-- Run after the row-aware API is deployed, with Cam journal writers paused.
-- A repeat execution leaves an already migrated journal untouched.
begin;
select pg_advisory_xact_lock(hashtext('cam-journal-revisions'));
-- Fence off writes from a deployment that still saves the whole journal.
lock table public.app_settings in access exclusive mode;

create table if not exists public.cam_journal_trades (
  id text primary key,
  position bigint not null,
  trade jsonb not null check (jsonb_typeof(trade) = 'object' and (trade->>'id') is not distinct from id),
  entry_date text generated always as (coalesce(trade->>'date', '')) stored,
  portfolio_key text generated always as (lower(btrim(coalesce(trade->>'portfolioTag', '')))) stored
);
create index if not exists cam_journal_trades_date_idx on public.cam_journal_trades (entry_date);
create index if not exists cam_journal_trades_portfolio_date_idx on public.cam_journal_trades (portfolio_key, entry_date);
alter table public.cam_journal_trades enable row level security;

do $migration$
declare
  live jsonb;
  source_trades jsonb;
  copied jsonb;
begin
  select value into live from public.app_settings where key = 'cam_journal_state' for update;
  if live is null or live->>'tradeStorage' = 'rows-v1' then return; end if;
  if strpos(live::text, 'data:image/') > 0 then
    raise exception 'Migrate embedded Cam screenshots before activating trade row storage.';
  end if;
  source_trades := coalesce(live->'trades', '[]'::jsonb);
  if jsonb_typeof(source_trades) <> 'array' or exists (
    select 1 from jsonb_array_elements(source_trades) as t(trade)
    where jsonb_typeof(trade) <> 'object' or jsonb_typeof(trade->'id') is distinct from 'string'
       or btrim(trade->>'id') = ''
  ) then
    raise exception 'Cam journal contains a trade without a usable ID. Migration stopped.';
  end if;
  if exists (select 1 from public.cam_journal_trades) then
    raise exception 'Cam row storage already contains data without an active migration marker.';
  end if;
  insert into public.cam_journal_trades (id, position, trade)
  select trade->>'id', ordinality, trade
  from jsonb_array_elements(source_trades) with ordinality as t(trade, ordinality);
  select coalesce(jsonb_agg(trade order by position), '[]'::jsonb) into copied from public.cam_journal_trades;
  if copied is distinct from source_trades then
    raise exception 'Cam trade migration did not reproduce the original trades.';
  end if;
  insert into public.cam_journal_revisions (state, reason) values (live, 'trade-row-migration');
  update public.app_settings set value = (live - 'trades') ||
    jsonb_build_object('tradeStorage', 'rows-v1', 'rowVersion', gen_random_uuid()::text), updated_at = now()
  where key = 'cam_journal_state';
end
$migration$;

do $guard$
begin
  if exists (select 1 from public.app_settings where key = 'cam_journal_state' and value->>'tradeStorage' = 'rows-v1')
     and not exists (
       select 1 from pg_constraint
       where conrelid = 'public.app_settings'::regclass and conname = 'cam_journal_requires_trade_rows'
     ) then
    alter table public.app_settings add constraint cam_journal_requires_trade_rows check (
      key <> 'cam_journal_state' or (
        (value->>'tradeStorage') is not distinct from 'rows-v1'
        and jsonb_typeof(value->'rowVersion') is not distinct from 'string'
        and not (value ? 'trades')
      )
    );
  end if;
end
$guard$;
commit;
