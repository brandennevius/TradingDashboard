type Money = { currency: string; amount: string | null };
type Balances = {
  net_value: Money | null;
  cash: Money[] | null;
  buying_power: Money[] | null;
  data_freshness?: { as_of?: string };
};
type Position = {
  units: string | null;
  price: string | null;
  currency: string;
  cash_equivalent?: boolean;
  instrument: { kind: string; symbol: string };
};
export type Snapshot = {
  equity: number | null;
  cash: number | null;
  buyingPower: number | null;
  invested: number | null;
  asOf: string | null;
  positionsAsOf: string | null;
  differences: string[];
};
export type BrokerRow = {
  portfolio: string;
  authorization: string;
  lastSync: string | null;
  failure: string | null;
  review: string | null;
  pnl: number;
  snapshot: Snapshot | null;
};

function decimal(value: string | null | undefined) {
  return value != null && String(value).trim() && Number.isFinite(Number(value)) ? Number(value) : null;
}
function usd(rows: Money[] | null) {
  if (!Array.isArray(rows) || rows.length !== 1 || rows[0].currency !== "USD") return null;
  return decimal(rows[0].amount);
}
export function snapshot(balances: Balances, positions: { results: Position[]; data_freshness?: { as_of?: string } }, journal: Map<string, number>, kinds: readonly string[] = ["stock","etf"]): Snapshot {
  let gross = 0;
  let complete = true;
  const quantities = new Map<string, number>();
  const differences: string[] = [];
  for (const position of positions.results) {
    if (position.cash_equivalent || position.instrument.kind === "cash") continue;
    const units = decimal(position.units);
    const price = decimal(position.price);
    const symbol = position.instrument.symbol?.toUpperCase();
    if (!symbol || units == null || !kinds.includes(position.instrument.kind)) {
      complete = false;
      differences.push((symbol || "Unknown position") + " · unable to reconcile");
      continue;
    }
    quantities.set(symbol, (quantities.get(symbol) || 0) + units);
    if (position.currency !== "USD" || price == null || price < 0) complete = false;
    else gross += Math.abs(units * price);
  }
  for (const symbol of new Set([...journal.keys(), ...quantities.keys()])) {
    const recorded = journal.get(symbol) || 0;
    const held = quantities.get(symbol) || 0;
    if (Math.abs(held - recorded) > 1e-7) differences.push(symbol + " · broker " + held + " / journal " + recorded);
  }
  return {
    equity: balances.net_value?.currency === "USD" ? decimal(balances.net_value.amount) : null,
    cash: usd(balances.cash), buyingPower: usd(balances.buying_power), invested: complete ? gross : null,
    asOf: balances.data_freshness?.as_of || null, positionsAsOf: positions.data_freshness?.as_of || null, differences
  };
}

export function totals(rows: BrokerRow[]) {
  function sum(field: "equity" | "cash" | "buyingPower" | "invested") {
    if (!rows.length || rows.some(row => row.snapshot?.[field] == null)) return null;
    return rows.reduce((total, row) => total + row.snapshot![field]!, 0);
  }
  const equity = sum("equity");
  const invested = sum("invested");
  const fresh = rows.every(row => {
    const age = Date.now() - Date.parse(row.snapshot?.asOf || "");
    return age >= 0 && age <= 86400000;
  });
  return { equity, cash: sum("cash"), buyingPower: sum("buyingPower"), invested,
    exposure: equity && equity > 0 && invested != null ? invested / equity * 100 : null,
    sizing: fresh && equity && equity > 0 ? equity : null,
    pnl: rows.reduce((total, row) => total + row.pnl, 0) };
}
