export const day = (value: string) => /^\d{4}-\d{2}-\d{2}$/.test(value) && Number.isFinite(Date.parse(value)) && new Date(value).toISOString().slice(0, 10) === value;
export function completedDay() { return new Date(Date.now() - 86400000).toISOString().slice(0, 10); }
export function accountHistory(account: unknown) {
  const sync = (account as { sync_status?: { transactions?: { first_transaction_date?: string; last_successful_sync?: string; initial_sync_completed?: boolean } } })?.sync_status?.transactions;
  const first = String(sync?.first_transaction_date || "").slice(0, 10);
  const last = String(sync?.last_successful_sync || "").slice(0, 10);
  return { first: day(first) ? first : "", last: day(last) ? last : "", initialComplete: sync?.initial_sync_completed !== false };
}

