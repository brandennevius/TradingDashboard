"use client";
import BrokerExposure, { useExposure } from "@/app/components/BrokerExposure";

import "./settings.css";

import SandboxPortfolioLinks from "@/app/components/SandboxPortfolioLinks";
import { usePortfolioSelection } from "@/lib/portfolio-selection";

import { ChangeEvent, useEffect, useMemo, useRef, useState } from "react";
import { useBrandenSnapshotActions } from "../BrandenSnapshotActionsContext";
import type { TradeLogEntry, TraderUser } from "@/lib/types";

type BrandenTradeColumnKey =
  | "status"
  | "side"
  | "symbol"
  | "setup"
  | "portfolio"
  | "openDate"
  | "entry"
  | "size"
  | "closeDate"
  | "exit"
  | "stop"
  | "commission"
  | "usedMargin"
  | "takeProfit"
  | "risk"
  | "cost"
  | "netReturn"
  | "r"
  | "mistake"
  | "custom"
  | "grade"
  | "review";

type BrandenColumnPreference = {
  key: BrandenTradeColumnKey;
  visible: boolean;
};

type PortfolioSettingsResponse = {
  portfolios?: string[];
  defaultPortfolio?: string;
};

const defaultBrandenColumns: BrandenColumnPreference[] = [
  { key: "status", visible: true },
  { key: "side", visible: true },
  { key: "symbol", visible: true },
  { key: "setup", visible: true },
  { key: "portfolio", visible: true },
  { key: "openDate", visible: true },
  { key: "entry", visible: true },
  { key: "size", visible: true },
  { key: "closeDate", visible: true },
  { key: "exit", visible: true },
  { key: "stop", visible: false },
  { key: "commission", visible: false },
  { key: "usedMargin", visible: false },
  { key: "takeProfit", visible: false },
  { key: "risk", visible: false },
  { key: "cost", visible: true },
  { key: "netReturn", visible: true },
  { key: "r", visible: true },
  { key: "mistake", visible: false },
  { key: "custom", visible: true },
  { key: "grade", visible: true },
  { key: "review", visible: true }
];

function currentDate() {
  const now = new Date();
  return `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, "0")}-${String(now.getDate()).padStart(2, "0")}`;
}

function sortedUnique(values: string[]) {
  return Array.from(new Set(values.map((value) => value.trim()).filter(Boolean))).sort((a, b) => a.localeCompare(b));
}

function normalizeColumns(value: unknown): BrandenColumnPreference[] {
  const seen = new Set<string>();
  const normalized: BrandenColumnPreference[] = [];

  if (Array.isArray(value)) {
    value.forEach((item) => {
      if (!item || typeof item !== "object") return;
      const raw = item as Record<string, unknown>;
      const key = String(raw.key || "") as BrandenTradeColumnKey;
      if (!defaultBrandenColumns.some((column) => column.key === key) || seen.has(key)) return;
      seen.add(key);
      normalized.push({ key, visible: "visible" in raw ? Boolean(raw.visible) : true });
    });
  }

  defaultBrandenColumns.forEach((column) => {
    if (!seen.has(column.key)) normalized.push(column);
  });

  return normalized;
}

function columnLabel(key: BrandenTradeColumnKey) {
  const labels: Record<BrandenTradeColumnKey, string> = {
    status: "Status",
    side: "Side",
    symbol: "Symbol",
    setup: "Setup",
    portfolio: "Portfolio",
    openDate: "Open Date",
    entry: "Entry",
    size: "Size",
    closeDate: "Close Date",
    exit: "Exit",
    stop: "Stop",
    commission: "Commission",
    usedMargin: "Used Margin",
    takeProfit: "Take Profit",
    risk: "Risk",
    cost: "Cost",
    netReturn: "Net Return",
    r: "R",
    mistake: "Mistake",
    custom: "Custom Tags",
    grade: "Grade",
    review: "Review"
  };
  return labels[key] || key;
}

function money(value: number) {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0
  }).format(Number.isFinite(value) ? value : 0);
}

type AccountLink = {history_first?:string;history_last?:string;overrides?:{symbol:string;field:string;broker:string;current_value:string}[];enabled?:boolean|null;success?:string;history?:{created:string;kind:string;detail:string}[];key:string; label:string; portfolio:string|null; checked:string};
function HistoricalImport({rows}:{rows:AccountLink[]}) {
  const [key,setKey]=useState("");
  const [start,setStart]=useState("");
  const [end,setEnd]=useState("");
  const [name,setName]=useState("");
  const [coverage,setCoverage]=useState<{key:string;first:string;last:string;initialComplete:boolean}|null>(null);
  const [coverageLoading,setCoverageLoading]=useState(false);
  const [coverageMessage,setCoverageMessage]=useState("");
  const yesterday=new Date(Date.now()-86400000).toISOString().slice(0,10);
  const selected=rows.find(row=>row.key===key);
  const current=coverage?.key===key ? coverage : null;
  const first=current?.first || selected?.history_first || "";
  const last=current?.last || selected?.history_last || "";
  const latest=last && last<yesterday ? last : yesterday;
  useEffect(()=>{
    if(!key || !selected?.enabled){setCoverageLoading(false);return;}
    const controller=new AbortController();
    setCoverageLoading(true);
    setCoverageMessage("");
    const form=new FormData(); form.set("preview",key); form.set("action","coverage");
    fetch("/api/snaptrade/history",{method:"POST",body:form,signal:controller.signal}).then(async res=>{
      if(!res.ok)throw Error();
      const data=await res.json();
      if(!controller.signal.aborted)setCoverage({key,...data});
    }).catch(()=>{if(!controller.signal.aborted)setCoverageMessage("Could not refresh available dates. Preview will check the broker history again.");})
      .finally(()=>{if(!controller.signal.aborted)setCoverageLoading(false);});
    return ()=>controller.abort();
  },[key,selected?.enabled]);
  function selectAccount(value:string) {
    const row=rows.find(account=>account.key===value);
    setKey(value); setStart(""); setEnd(""); setCoverage(null); setCoverageMessage("");
    setName(row?.portfolio ? row.portfolio+" analysis" : "Brokerage analysis");
  }
  return <article id="historical-import" className="branden-settings-card">
    <h2>Import historical trades</h2>
    <p>Choose a SnapTrade Sandbox account and date range to reconstruct closed trades in a separate analysis portfolio. Historical portfolios are excluded from All live portfolios.</p>
    <form method="post" action={selected?.enabled ? "/api/snaptrade/history" : "/api/snaptrade/start"}>
      <input type="hidden" name="mode" value="history" />
      <div className="settings-history-fields">
        <label>Brokerage account<select name="preview" required value={key} onChange={e=>selectAccount(e.target.value)}><option value="">Choose account</option>{rows.map(row=><option value={row.key} key={row.key}>{row.portfolio ? row.portfolio+" · " : ""}{row.label}</option>)}</select></label>
        <label>From (optional)<input name="start" type="date" value={start} min={first || undefined} max={end || latest} onChange={e=>setStart(e.target.value)}/></label>
        <label>Through<input name="end" required type="date" value={end || latest} min={start || first || undefined} max={latest} onChange={e=>setEnd(e.target.value)}/></label>
        <label>New analysis portfolio<input name="name" type="text" required maxLength={80} value={name} onChange={e=>setName(e.target.value)} placeholder="e.g. IBKR 2025"/></label>
      </div>
      <p className="settings-support-copy">Available history: {first || "earliest available"} to {last || "last completed sync"}. Leave From blank for all available history.</p>
      {coverageLoading && <p role="status">Checking available transaction dates…</p>}
      {coverageMessage && <p role="status">{coverageMessage}</p>}
      {current?.initialComplete===false && <p role="status">SnapTrade is still loading this account’s initial history.</p>}
      <button type="submit" className="trade-primary-button" disabled={!selected || coverageLoading || current?.initialComplete===false || !name.trim() || Boolean(start && start>(end||latest))}>{selected?.enabled ? "Preview historical import" : "Authorize and preview"}</button>
    </form>
  </article>;
}

function SandboxHistoryImport(){
  const [rows,setRows]=useState<AccountLink[]>([]);
  useEffect(()=>{
    fetch("/api/demo/snaptrade/status",{cache:"no-store"}).then(r=>r.json()).then(data=>{
      if(Array.isArray(data.accounts))setRows(data.accounts.map((a:{key:string;name:string;portfolio:string;coverage:{first:string;last:string}})=>({key:a.key,label:a.name,portfolio:a.portfolio,enabled:true,checked:"",history_first:a.coverage.first,history_last:a.coverage.last})));
    }).catch(()=>undefined);
  },[]);
  return rows.length?<HistoricalImport rows={rows}/>:<article id="historical-import" className="branden-settings-card"><h2>Import historical trades</h2><p>Connect a Sandbox account to access its transaction history.</p><a href="/journal/branden/brokerage-demo">Connect Sandbox</a></article>;
}

function SnapTradeCheck({portfolios}:{portfolios:string[]}) {
  const [rows,setRows]=useState<AccountLink[]>([]);
  const [account,pick]=useState("");
  const [portfolio,choose]=useState("");
  const [message,notify]=useState("");
  const [busy,setBusy]=useState(false);
  const selected=rows.find(r=>r.key===account && !r.portfolio);
  const available=portfolios.filter(p=>!rows.some(r=>r.portfolio===p) && !/^(demo|all portfolios)$/i.test(p));
  async function loadLinks(){
    const res=await fetch("/api/snaptrade/links",{cache:"no-store"});
    if(!res.ok) throw Error();
    setRows(await res.json());
  }
  useEffect(()=>{loadLinks().catch(()=>notify("Could not load account links. Refresh to retry."))},[]);
  async function update(row:AccountLink,name:string){
    const action=row.portfolio?"unlink":"link";
    if(!window.confirm((row.portfolio?"Unlink ":"Link ")+row.label+(row.portfolio?" from ":" to ")+name+"? Your trades will stay unchanged.")) return;
    setBusy(true);
    try {
      const res=await fetch("/api/snaptrade/links",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({action,key:row.key,portfolio:name})});
      pick(""); choose(""); setResult("");
      await loadLinks();
      notify(res.ok?(row.portfolio?"Portfolio unlinked.":"Portfolio linked. No trades imported."):"Link unavailable. Refresh accounts and check existing links.");
    } catch {notify("Refresh Settings to verify the saved link.")}
    finally {setBusy(false)}
  }
  const [result, setResult] = useState("");
  useEffect(() => {
    const url = new URL(window.location.href);
    const outcome = url.searchParams.get("snaptrade");
    if (!outcome) return;
    setResult(outcome);
    url.searchParams.delete("snaptrade");
    window.history.replaceState(window.history.state, "", url);
  }, []);
  const messages: Record<string, string> = {
    enabled:"Daily sync enabled. New trades qualify starting the next UTC day.",
    "enable-failed":"Could not save read access. Check the selected account and retry.",
    disconnected:"Daily sync disabled and its authorization revoked.",
    "disconnect-error":"Disconnect failed. Check sync status and retry.",
    "sync-failed":"Sync could not be confirmed. Check your journal and run a fresh preview before retrying.",
    "undo-failed":"No unchanged batch could be undone. Check whether a trade was edited or removed.",
    undone:"Reversed the last unchanged SnapTrade batch.",
    "preview-failed": "Could not compare this account. Refresh accounts and confirm the link. No trades changed.",
    verified: "SnapTrade returned linked accounts. Connection test passed.",
    empty: "Authorization succeeded. Link an account in SnapTrade Personal and try again.",
    invalid: "This request expired or was already used. Start a new check.",
    cancelled: "Authorization was cancelled or declined.",
    exchange: "Token exchange failed. Check the OAuth credentials and redirect URL.",
    accounts: "SnapTrade returned an unexpected account list format.",
    unavailable: "Connection test unavailable. Check the server configuration and try again."
  };
  return (
    <article id="brokerage" className="branden-settings-card settings-brokerage">
      <div className="settings-section-heading">
        <div>
          <h2>Brokerage</h2>
          <p>Connect your brokerage accounts through SnapTrade.</p>
        </div>
        <form action="/api/snaptrade/start" method="post">
          <button className="trade-muted-button" type="submit">{rows.length ? "Refresh accounts" : "Connect SnapTrade"}</button>
        </form>
      </div>
      {rows.filter(r=>r.portfolio).map(r=><section key={r.key} className="settings-account" aria-label={r.portfolio || undefined}>
        <div className="settings-section-heading">
          <div><h3>{r.portfolio}</h3><p>{r.label}</p></div>
          <span className="settings-sync-state" data-state={r.enabled ? "on" : r.enabled === false ? "paused" : "off"}>
            Daily sync {r.enabled ? "on" : r.enabled === false ? "paused" : "off"}
          </span>
        </div>
        <dl className="settings-account-meta">
          <div><dt>Last successful sync</dt><dd>{r.success ? new Date(r.success).toLocaleString() : "None yet"}</dd></div>
          <div><dt>Account verified</dt><dd>{new Date(r.checked).toLocaleString()}</dd></div>
        </dl>
        <div className="branden-settings-actions settings-sync-actions">
        {r.enabled==null ? <form method="post" action="/api/snaptrade/start" onSubmit={e=>{if(!window.confirm("Allow encrypted storage of read-only authorization and daily imports for "+r.portfolio+"? Existing trades will not be changed."))e.preventDefault()}}>
          <input type="hidden" name="preview" value={r.key}/><input type="hidden" name="mode" value="daily"/>
          <button type="submit" className="trade-primary-button">Enable daily sync</button>
        </form> : <form method="post" action="/api/snaptrade/daily">
          <input type="hidden" name="key" value={r.key}/>
          <button type="submit" className="trade-muted-button" name="action" value="disable">Disconnect daily sync</button>
        </form>}
        <form method="post" action={r.enabled?"/api/snaptrade/daily":"/api/snaptrade/start"} className="branden-settings-actions">
          <input type="hidden" name="key" value={r.key}/>
          <input type="hidden" name="preview" value={r.key} />
          <button type="submit" className={r.enabled ? "trade-primary-button" : "trade-muted-button"}>Preview sync</button>

        </form>
        </div>
        <p className="settings-support-copy">Preview covers the last 30 days. Daily sync runs at 11:15 UTC and imports eligible fills after activation.</p>
        <details className="settings-details"><summary>Protected journal values</summary>
          <p>Sync updates matched positions and keeps stops, setups, notes and attachments. Edited broker fields are flagged for review.</p>
          {r.overrides?.map((v,i)=><p key={i}>{v.symbol} · {v.field} · imported {v.broker} → journal {v.current_value}</p>)}
          {!r.overrides?.length && <p>No changes to imported prices, quantity or commission detected.</p>}
        </details>
        <details className="settings-details"><summary>Sync history ({r.history?.length||0})</summary>
        {r.history?.map((h,i)=><p key={i}><strong>{h.kind}</strong> · {new Date(h.created).toLocaleString()}<br/>{h.detail}</p>)}
        {!r.history?.length && <p>No sync events yet.</p>}</details>
        <details className="settings-details">
          <summary>Manage connection</summary>
          <p>Daily sync supports USD stock and ETF long trades, up to 250 fills per check. Conflicting fills need review.</p>
          <div className="branden-settings-actions">
        <form method="post" action="/api/snaptrade/apply" onSubmit={e=>{if(!window.confirm("Remove the latest unchanged SnapTrade batch from "+r.portfolio+"? This rolls back that batch when the affected trades have had no subsequent edits."))e.preventDefault()}}>
          <input type="hidden" name="undo" value={r.key}/>
          <input type="hidden" name="confirm" value="yes"/>
          <button type="submit" className="trade-muted-button">Undo last SnapTrade import</button>
        </form>
        <button type="button" className="trade-muted-button" disabled={busy || r.enabled!=null} onClick={()=>update(r,r.portfolio!)}>Unlink</button>{r.enabled!=null && <small> Disconnect daily sync before unlinking.</small>}
          </div>
        </details>
      </section>)}
      {rows.some(r=>!r.portfolio) && <div className="settings-account settings-link-account">
        <h3>Link a portfolio</h3>
        <p>Match the last four characters to your brokerage statement. Choose within 15 minutes.</p>
        <div className="branden-settings-actions">
          <select aria-label="SnapTrade account" value={account} onChange={e=>pick(e.target.value)}>
            <option value="">Choose account</option>
            {rows.filter(r=>!r.portfolio).map(r=><option key={r.key} value={r.key}>{r.label}</option>)}
          </select>
          <select aria-label="Existing portfolio" value={portfolio} onChange={e=>choose(e.target.value)}>
            <option value="">Choose existing portfolio</option>
            {available.map(p=><option key={p}>{p}</option>)}
          </select>
          <button type="button" className="trade-primary-button" disabled={busy || !selected || !available.includes(portfolio)} onClick={()=>selected && update(selected,portfolio)}>Link portfolio</button>
        </div>
      </div>}
      {message && <p role="status">{message}</p>}
      {/^imported-\d+$/.test(result) && <p role="status">Applied {result.slice(9)} trade changes. Preview again to verify.</p>}
      {/^transactions-[45][0-9]{2}$/.test(result) && <p role="status">Transaction lookup failed (HTTP {result.slice(-3)}). No changes made.</p>}
      {/^http-[45][0-9]{2}$/.test(result) && <p role="status">SnapTrade account lookup failed (HTTP {result.slice(5)}). Try again or report this status.</p>}
      {Object.hasOwn(messages, result) && <p role="status">{messages[result]}</p>}
    </article>
  );
}

export default function BrandenSettingsPage() {
  const {
    canGenerateSnapshot,
    generateDailySnapshot,
    generateAndSendDailySnapshot,
    generateMtdSnapshot,
    generateAndSendMtdSnapshot,
    isGeneratingDailySnapshot,
    isGeneratingMtdSnapshot,
    isMtdEmailConfigured
  } = useBrandenSnapshotActions();
  const backupInputRef = useRef<HTMLInputElement | null>(null);
  const brokerData = useExposure();
  const [user, setUser] = useState<TraderUser | null>(null);
  const [portfolios, setPortfolios] = useState<string[]>([]);
  const [defaultPortfolio, setDefaultPortfolio] = useState("");
  const [activePortfolio, setActivePortfolio, initializePortfolio] = usePortfolioSelection("");
  const [newPortfolio, setNewPortfolio] = useState("");
  const [trades, setTrades] = useState<TradeLogEntry[]>([]);
  const [selectedHiddenTradeIds, setSelectedHiddenTradeIds] = useState<string[]>([]);
  const [preferences, setPreferences] = useState<Record<string, BrandenColumnPreference[]>>({});
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const [isLoading, setIsLoading] = useState(true);

  const canEdit = user?.id === "branden" && !user.readOnly;
  const columnScope = activePortfolio || "__all__";
  const activeColumns = useMemo(
    () => normalizeColumns(preferences[columnScope] || preferences.__all__ || defaultBrandenColumns),
    [columnScope, preferences]
  );
  const hiddenTrades = useMemo(
    () =>
      trades
        .filter((trade) => trade.userId === "branden" && trade.hidden)
        .sort((a, b) => (b.entryDate || "").localeCompare(a.entryDate || "") || a.symbol.localeCompare(b.symbol)),
    [trades]
  );
  const selectedHiddenTrades = useMemo(
    () => hiddenTrades.filter((trade) => selectedHiddenTradeIds.includes(trade.id)),
    [hiddenTrades, selectedHiddenTradeIds]
  );
  const allHiddenSelected = hiddenTrades.length > 0 && hiddenTrades.every((trade) => selectedHiddenTradeIds.includes(trade.id));

  useEffect(() => {
    let cancelled = false;

    async function loadSettings() {
      setIsLoading(true);
      setError("");

      const [sessionResponse, portfolioResponse, columnResponse, tradeResponse] = await Promise.all([
        fetch("/api/session", { cache: "no-store" }),
        fetch("/api/settings/branden-portfolios", { cache: "no-store" }),
        fetch("/api/settings/branden-columns", { cache: "no-store" }),
        fetch("/api/trades", { cache: "no-cache" })
      ]);

      const sessionData = await sessionResponse.json().catch(() => ({}));
      const portfolioData = (await portfolioResponse.json().catch(() => ({}))) as PortfolioSettingsResponse & { error?: string };
      const columnData = await columnResponse.json().catch(() => ({}));
      const tradeData = await tradeResponse.json().catch(() => ({}));

      if (cancelled) return;

      if (!sessionResponse.ok || !portfolioResponse.ok || !columnResponse.ok || !tradeResponse.ok) {
        setError(sessionData.error || portfolioData.error || columnData.error || tradeData.error || "Could not load settings.");
        setIsLoading(false);
        return;
      }

      setUser(sessionData.user || null);
      setPortfolios(Array.isArray(portfolioData.portfolios) ? portfolioData.portfolios : []);
      setDefaultPortfolio(String(portfolioData.defaultPortfolio || ""));
      initializePortfolio(String(portfolioData.defaultPortfolio || ""));
      setTrades(Array.isArray(tradeData.trades) ? tradeData.trades : []);
      setPreferences(columnData.preferences && typeof columnData.preferences === "object" ? columnData.preferences : {});
      setIsLoading(false);
    }

    loadSettings().catch((loadError) => {
      if (!cancelled) {
        setError(loadError instanceof Error ? loadError.message : "Could not load settings.");
        setIsLoading(false);
      }
    });

    return () => {
      cancelled = true;
    };
  }, []);

  async function saveColumns(nextPreferences: Record<string, BrandenColumnPreference[]>) {
    const response = await fetch("/api/settings/branden-columns", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ preferences: nextPreferences })
    });
    const data = await response.json().catch(() => ({}));

    if (!response.ok) {
      setStatus(data.error || "Could not save column settings.");
      return;
    }

    setPreferences(data.preferences && typeof data.preferences === "object" ? data.preferences : nextPreferences);
    setStatus("Column settings saved.");
  }

  function toggleColumn(key: BrandenTradeColumnKey) {
    const nextColumns = activeColumns.map((column) => (column.key === key ? { ...column, visible: !column.visible } : column));
    void saveColumns({ ...preferences, [columnScope]: nextColumns });
  }

  function toggleHiddenTradeSelection(tradeId: string) {
    setSelectedHiddenTradeIds((current) =>
      current.includes(tradeId) ? current.filter((selectedId) => selectedId !== tradeId) : [...current, tradeId]
    );
  }

  function toggleAllHiddenTrades() {
    setSelectedHiddenTradeIds(allHiddenSelected ? [] : hiddenTrades.map((trade) => trade.id));
  }

  async function unhideSelectedTrades() {
    if (!canEdit) {
      setStatus("Read-only access. Hidden trades cannot be restored.");
      return;
    }

    if (!selectedHiddenTrades.length) {
      setStatus("Select hidden trades to restore.");
      return;
    }

    setStatus(`Restoring ${selectedHiddenTrades.length} hidden ${selectedHiddenTrades.length === 1 ? "trade" : "trades"}...`);
    setError("");

    try {
      const updatedTrades: TradeLogEntry[] = [];
      for (const trade of selectedHiddenTrades) {
        const customTags = trade.customTags.filter((tag) => tag !== "Manually hidden");
        const response = await fetch(`/api/trades/${encodeURIComponent(trade.id)}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ hidden: false, customTags })
        });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) {
          throw new Error(data.error || `Could not restore ${trade.symbol}.`);
        }
        if (data.trade) updatedTrades.push(data.trade);
      }

      setTrades((current) =>
        current.map((trade) => updatedTrades.find((updated) => updated.id === trade.id) || trade)
      );
      setSelectedHiddenTradeIds([]);
      setStatus(`${updatedTrades.length} hidden ${updatedTrades.length === 1 ? "trade" : "trades"} restored.`);
    } catch (unhideError) {
      setError(unhideError instanceof Error ? unhideError.message : "Could not restore hidden trades.");
    }
  }

  async function savePortfolios(nextPortfolios: string[], nextDefaultPortfolio = defaultPortfolio) {
    const normalizedPortfolios = sortedUnique(nextPortfolios);
    const normalizedDefault = nextDefaultPortfolio && normalizedPortfolios.includes(nextDefaultPortfolio) ? nextDefaultPortfolio : "";
    const response = await fetch("/api/settings/branden-portfolios", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ portfolios: normalizedPortfolios, defaultPortfolio: normalizedDefault })
    });
    const data = await response.json().catch(() => ({}));

    if (!response.ok) {
      setStatus(data.error || "Could not save portfolios.");
      return;
    }

    setPortfolios(Array.isArray(data.portfolios) ? data.portfolios : normalizedPortfolios);
    setDefaultPortfolio(String(data.defaultPortfolio || ""));
    setStatus("Portfolio settings saved.");
  }

  function createPortfolio() {
    const name = newPortfolio.trim();
    if (!name) {
      setStatus("Enter a portfolio name.");
      return;
    }
    void savePortfolios([...portfolios, name]).then(() => {
      setActivePortfolio(name);
      setNewPortfolio("");
    });
  }

  async function exportBackup() {
    setStatus("Preparing full journal backup...");
    const response = await fetch("/api/settings/branden-backup", { cache: "no-store" });
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      setStatus(data.error || "Could not export the journal backup.");
      return;
    }
    const blob = await response.blob();
    const disposition = response.headers.get("Content-Disposition") || "";
    const fileName = disposition.match(/filename="([^"]+)"/)?.[1] || `branden-journal-backup-${currentDate()}.json`;
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = fileName;
    link.click();
    URL.revokeObjectURL(url);
    setStatus("Full journal backup exported.");
  }

  async function importBackup(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.currentTarget.value = "";
    if (!file) return;

    const confirmed = window.confirm(
      "Restore this full Branden journal backup?\n\nThis replaces the current Branden trades, reports, settings, watchlists, market-cycle history, and trade screenshots with the contents of the backup file."
    );
    if (!confirmed) return;

    setStatus("Validating and restoring journal backup...");
    try {
      const backup = JSON.parse(await file.text());
      const response = await fetch("/api/settings/branden-backup", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(backup)
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        setStatus(data.error || "Could not import the journal backup.");
        return;
      }
      setStatus(
        `Backup restored: ${data.restored?.trades || 0} trades, ${data.restored?.reports || 0} reports, ${data.restored?.screenshots || 0} screenshots. Reloading...`
      );
      window.setTimeout(() => window.location.reload(), 800);
    } catch (importError) {
      setStatus(importError instanceof Error ? importError.message : "The selected backup file is invalid.");
    }
  }

  return (
    <div className="branden-journal-content journal-settings">
        <header className="branden-route-header">
          <div>
            <p className="eyebrow">Branden journal</p>
            <h1>Settings</h1>
            <span>Manage brokerage connections, reports, backups, and trade log preferences.</span>
          </div>
        </header>

        {status ? <p className="status trade-log-status">{status}</p> : null}
        {error ? <p className="status error">{error}</p> : null}
        {isLoading ? <p className="status">Loading settings...</p> : null}

        <input ref={backupInputRef} className="trade-file-input" type="file" accept="application/json,.json" onChange={importBackup} />

        {!isLoading && !error ? (
          <section className="column-settings-panel">
            {!canEdit && user && process.env.NEXT_PUBLIC_JOURNAL_DEMO !== "1" ? <p className="muted">Read-only access. Settings cannot be changed.</p> : null}
            {(canEdit || process.env.NEXT_PUBLIC_JOURNAL_DEMO === "1") && <BrokerExposure data={brokerData} health />}
            <div className="branden-settings-grid settings-overview">
              {canEdit && <SnapTradeCheck portfolios={portfolios} />}
              {process.env.NEXT_PUBLIC_JOURNAL_DEMO === "1" && <SandboxPortfolioLinks/>}
              {process.env.NEXT_PUBLIC_JOURNAL_DEMO === "1" && <SandboxHistoryImport/>}
              <div className="settings-utilities">
              <article className="branden-settings-card">
                <h2>Snapshot reports</h2>
                <p>Email or download a snapshot for the selected portfolio.</p>
                <div className="settings-report-row">
                  <h3>Daily</h3>
                  <div className="branden-settings-actions">
                    <button aria-label="Email daily snapshot" className="trade-primary-button" type="button" disabled={!canGenerateSnapshot || isGeneratingDailySnapshot} onClick={generateAndSendDailySnapshot}>
                    {isGeneratingDailySnapshot ? "Generating Daily Snapshot..." : "Email"}
                  </button>
                    <button aria-label="Download daily snapshot" className="trade-muted-button" type="button" disabled={!canGenerateSnapshot || isGeneratingDailySnapshot} onClick={generateDailySnapshot}>
                    Download
                  </button>
                  </div>
                </div>
                <div className="settings-report-row">
                  <h3>Month to date</h3>
                  <div className="branden-settings-actions">
                    <button aria-label="Email month-to-date snapshot" className="trade-primary-button" type="button" disabled={!canGenerateSnapshot || isGeneratingMtdSnapshot || !isMtdEmailConfigured} onClick={generateAndSendMtdSnapshot}>
                    {isGeneratingMtdSnapshot ? "Generating MTD Snapshot..." : "Email"}
                  </button>
                    <button aria-label="Download month-to-date snapshot" className="trade-muted-button" type="button" disabled={!canGenerateSnapshot || isGeneratingMtdSnapshot} onClick={generateMtdSnapshot}>
                    Download
                  </button>
                  </div>
                </div>
                {!isMtdEmailConfigured ? <p className="muted">MTD email delivery is disabled until SMTP settings are configured.</p> : null}
              </article>
              <article className="branden-settings-card">
                <h2>Journal backup</h2>
                <p>Export or restore trades, executions, screenshots, setup builder data, watchlists, portfolios, and settings.</p>
                <div className="branden-settings-actions">
                  <button className="trade-muted-button" type="button" onClick={exportBackup}>
                    Export Backup
                  </button>
                  <button className="trade-danger-button" type="button" onClick={() => backupInputRef.current?.click()} disabled={!canEdit}>
                    Restore Backup
                  </button>
                </div>
              </article>
              </div>
            </div>

            <section className="settings-section">
            <div className="column-settings-head">
              <div>
                <h2>Trade log columns</h2>
                <p>Choose which columns appear in your trade log.</p>
              </div>
              <label>
                Column scope
                <select value={activePortfolio} onChange={(event) => setActivePortfolio(event.target.value)}>
                  <option value="">Default / all portfolios</option>
                  {portfolios.map((portfolio) => (
                    <option key={portfolio} value={portfolio}>
                      {portfolio}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <div className="column-settings-list">
              {activeColumns.map((column) => (
                <div className="column-settings-row" key={column.key}>
                  <label>
                    <input type="checkbox" checked={column.visible} onChange={() => toggleColumn(column.key)} disabled={!canEdit} />
                    {columnLabel(column.key)}
                  </label>
                </div>
              ))}
            </div>

            </section>

            <section className="hidden-trades-panel settings-section">
              <div className="hidden-trades-head">
                <div>
                  <h2>Hidden trades</h2>
                  <p>{hiddenTrades.length} hidden {hiddenTrades.length === 1 ? "trade" : "trades"}</p>
                </div>
                <div className="hidden-trades-actions">
                  <button className="trade-muted-button" type="button" onClick={unhideSelectedTrades} disabled={!canEdit || !selectedHiddenTrades.length}>
                    Restore selected
                  </button>
                </div>
              </div>
              <div className="hidden-trades-table-wrap">
                <table className="hidden-trades-table">
                  <thead>
                    <tr>
                      <th>
                        <input
                          type="checkbox"
                          checked={allHiddenSelected}
                          disabled={!hiddenTrades.length}
                          aria-label={allHiddenSelected ? "Clear hidden trade selection" : "Select all hidden trades"}
                          onChange={toggleAllHiddenTrades}
                        />
                      </th>
                      <th>Symbol</th>
                      <th>Status</th>
                      <th>Side</th>
                      <th>Open Date</th>
                      <th>Close Date</th>
                      <th>Net Return</th>
                      <th>Portfolio</th>
                      <th>Tags</th>
                    </tr>
                  </thead>
                  <tbody>
                    {hiddenTrades.map((trade) => (
                      <tr key={trade.id}>
                        <td>
                          <input
                            type="checkbox"
                            checked={selectedHiddenTradeIds.includes(trade.id)}
                            aria-label={`Select hidden ${trade.symbol} trade from ${trade.entryDate}`}
                            onChange={() => toggleHiddenTradeSelection(trade.id)}
                          />
                        </td>
                        <td>#{trade.symbol}</td>
                        <td>{trade.status}</td>
                        <td>{trade.side}</td>
                        <td>{trade.entryDate || "-"}</td>
                        <td>{trade.exitDate || "-"}</td>
                        <td>{money(trade.pnl)}</td>
                        <td>{trade.portfolioTag || "-"}</td>
                        <td>{trade.customTags.length ? trade.customTags.join(", ") : "-"}</td>
                      </tr>
                    ))}
                    {!hiddenTrades.length ? (
                      <tr>
                        <td colSpan={9}>No hidden trades.</td>
                      </tr>
                    ) : null}
                  </tbody>
                </table>
              </div>
            </section>
          </section>
        ) : null}
      </div>
  );
}
