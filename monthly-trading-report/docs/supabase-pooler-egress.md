# Supabase pooler egress

The December 27, 2026 restriction followed 5.55 GB of shared pooler egress against a 5.5 GB allowance. A 31-day cycle at that allowance averages about 177 MB per day. December 24 used 813 MB. Supabase's category totals identify the pooler. They do not identify a query or distinguish app connections from the backup runner.

## Reads on each page

| Action | PostgreSQL data returned to the application |
| --- | --- |
| Branden Dashboard | Visible Branden trades for all available dates and portfolios, relevant settings, and a separate three-column account-equity history. Date and portfolio filters run in the browser. |
| Branden Trade Log | The same visible Branden trade feed, plus a separate market-context request. Market context uses six trade columns and compact market-state rows. The detail request filters by trade ID and loads full market snapshots for the detail view. |
| Repeat Dashboard or Trade Log request with a current validator | The database returns a version token covering the scoped trade and settings rows. A matching token skips the payload queries. |
| Legacy workspace | The shared trade and monthly report feeds serve the existing Branden/Cam workspace. Repeat trade reads can validate against a database token. The dedicated Branden Settings page asks for hidden trades for its journal owner. |
| CF import | An existence check for broker type, then one read scoped to the selected owner and portfolio. |
| Cam Journal | One shared settings row, `cam_journal_state`. A repeat cache validation can read only its version. The current state includes trade and setup history and screenshot references. |
| Cam save or database snapshot | PostgreSQL copies the live state to the revision table internally and returns metadata. |
| Nightly Mac backup | A full `pg_dump`, including all Cam revision payloads and other PostgreSQL data. The backup also reads object references and retrieves missing image bytes from their configured source. |

Normal page loads never select the historical Cam revision payloads. A revision row has a snapshot of the shared journal and no per-user key. The full nightly database dump includes these rows regardless of the user or date. The dump is compressed on the runner, after PostgreSQL sends the table data. An 85 MB database size on disk alone cannot establish how many bytes that dump sent.

## Attribute the next spike

Use the Supabase SQL Editor on the journal project for the following read-only measurements. Both queries return aggregates. Run them before and after the same time window to compare workload changes. The statement counters are cumulative since their reset, and query row counts do not measure network bytes.

```sql
select stats_reset from extensions.pg_stat_statements_info;

select case
         when query ~* '^copy[[:space:]].*cam_journal_revisions' then 'revision dump'
         when query ~* '^copy[[:space:]]' then 'other copy'
         when query ~* 'cam_journal_revisions' then 'revision maintenance'
         when query ~* '(from|join)[[:space:]]+([[:alnum:]_]+\.)?trade_logs' then 'trade reads'
         when query ~* 'market_context_history' then 'market archive'
         when query ~* 'app_settings' then 'settings'
         else 'other'
       end as workload,
       sum(calls) as calls, sum(rows) as rows_returned,
       round(sum(total_exec_time)::numeric, 2) as execution_ms
from extensions.pg_stat_statements
where dbid = (select oid from pg_database where datname = current_database())
group by 1
order by rows_returned desc;
```

```sql
select reason, count(*) as revisions,
       coalesce(sum(octet_length(state::text)), 0) as expanded_state_bytes,
       coalesce(sum(pg_column_size(state)), 0) as stored_state_bytes
from public.cam_journal_revisions
group by reason
order by expanded_state_bytes desc;
```

Check the backup runner's `last-run.log` and the restore-point manifest timestamps against the pooler usage buckets. New runs label the PostgreSQL connections and log the dump's start time, end time, and compressed file size. The compressed size is useful for comparing runs. The expanded revision size and changes in `COPY` counters are better clues to the traffic leaving PostgreSQL. Vercel Trade Log timing events distinguish full loads from revalidations that skipped the payload.

Compare those measurements during a normal journal session and a window containing one backup after quota access returns. Keep all screenshots and all backup data during measurement. The December peak days predate the available Vercel runtime logs, so a source-specific byte total for those days requires retained Supabase statistics or backup records.
