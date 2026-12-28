# Cam journal trade storage

Cam’s journal uses individual PostgreSQL rows for trades after the row-storage migration. Each row keeps the full original trade record, including its ID, order, executions, grade, notes, and screenshot references. The shared journal settings row holds setups, portfolios, tags, the watchlist, and monthly reviews.

The initial dashboard request reads compact chart and filter fields. Date and portfolio changes can query those rows in PostgreSQL. Opening the Trade Log or another journal view loads full records. Import and export also load the full journal before using it. A save sends changed trades and settings with the version the browser last read. The server rejects an outdated version so a second browser cannot silently overwrite a newer save.

## Activation

1. Deploy the row-aware API and browser code. Before the database migration, the app continues to use the existing whole-journal storage. Wait for working database access and rehearse on an isolated copy first.
2. Take and verify a restorable encrypted backup. Record Cam’s trade count and compare representative P&L, grades, reviews, and screenshot previews. Pause Cam journal writers and drain older deployments that could still write the legacy document.
3. Apply `migrations/20261228-cam-trade-rows.sql` as the database owner. In one transaction, it copies the trades, verifies the copied JSON and order against the original array, keeps a migration checkpoint, and switches the active layout. Missing or duplicate IDs, embedded image data, or a mismatched copy cause rollback.
4. Open the dashboard, check the same totals and filtered scopes, then open a trade and verify its full record and screenshot. Save a small edit and confirm it survives reloading. Confirm the Mac backup includes the new table and rehearse restoring a point taken after activation.

Leave previous recovery checkpoints in place during activation. The migration requires no screenshot changes. Production activation is an explicit database operation.

## Recovery

Pause journal writes and verify a fresh backup before changing the storage layout. Restore a post-migration backup with the matching row-aware app release. To return to the legacy layout while retaining newer edits, take the journal advisory lock in a transaction and reconstruct the settings document with the current rows aggregated by `position, id`. Verify the reconstructed array, then replace the settings value without `tradeStorage` or `rowVersion`. Keep the rows and checkpoints until the recovery has been verified. Re-activation then needs a fresh migration rehearsal because the migration rejects existing rows without an active marker.
