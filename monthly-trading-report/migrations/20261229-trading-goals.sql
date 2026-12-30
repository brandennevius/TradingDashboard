-- Goals uses the dashboard's server-side PostgreSQL connection and session checks.
create table if not exists public.trading_goal_entries (
  id uuid primary key,
  kind text not null check (kind in ('idea', 'goal', 'progress', 'review')),
  parent_id uuid references public.trading_goal_entries(id),
  author text not null check (author in ('branden', 'cam')),
  created_at timestamptz not null default now(),
  revision integer not null default 1,
  data jsonb not null check (jsonb_typeof(data) = 'object'),
  check (
    (kind = 'idea' and parent_id is null)
    or kind = 'goal'
    or (kind in ('progress', 'review') and parent_id is not null)
  )
);

create index if not exists trading_goal_entries_parent_idx
  on public.trading_goal_entries (parent_id);

create unique index if not exists trading_goal_review_quarter
  on public.trading_goal_entries (parent_id, (data->>'quarter')) where kind = 'review';

alter table public.trading_goal_entries enable row level security;
revoke all on table public.trading_goal_entries from public, anon, authenticated, service_role;
