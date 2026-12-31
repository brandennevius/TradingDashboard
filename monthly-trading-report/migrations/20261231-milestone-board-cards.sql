alter table public.trading_goal_entries
  drop constraint trading_goal_entries_kind_check,
  drop constraint trading_goal_entries_check,
  add constraint trading_goal_entries_kind_check
    check (kind in ('idea', 'goal', 'card', 'progress', 'review')),
  add constraint trading_goal_entries_check
    check (
      (kind = 'idea' and parent_id is null)
      or kind = 'goal'
      or (kind in ('progress', 'review', 'card') and parent_id is not null)
    );
