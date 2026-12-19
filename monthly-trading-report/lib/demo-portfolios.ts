import type { SandboxDataset } from "./demo-sandbox";
import { isHistoricalPortfolio } from "./historical-portfolio";

export const demoPortfoliosCookie = "journal_demo_portfolios";
const cookieLimit = 3000;
type PortfolioLink = { key: string; portfolio: string };
export type DemoPortfolioState = { portfolios: string[]; links: PortfolioLink[]; defaultPortfolio: string; automaticPortfolios: string[] };

function validName(input: unknown): input is string {
  return typeof input === "string" && input.trim() === input && input.length > 0 && input.length <= 80 &&
    !/[\x00-\x1f]/.test(input) && !isHistoricalPortfolio(input) && !/^(all (live )?portfolios|history\s*\/)/i.test(input);
}

const sameName = (first: string, second: string) => first.toLowerCase() === second.toLowerCase();

export function readDemoPortfolios(value: string | undefined, dataset: SandboxDataset): DemoPortfolioState {
  let stored: Partial<DemoPortfolioState> = {};
  if (value && value.length <= cookieLimit) {
    try { stored = JSON.parse(Buffer.from(value, "base64url").toString("utf8")) || {}; } catch { /* Default account mappings. */ }
  }
  const portfolios: string[] = [];
  if (Array.isArray(stored.portfolios)) {
    for (const name of stored.portfolios) {
      if (validName(name) && !portfolios.some(p => sameName(p, name))) portfolios.push(name);
    }
  }
  // Older demo sessions retained their generated account-name portfolios after linking.
  const automaticPortfolios = Array.isArray(stored.automaticPortfolios)
    ? portfolios.filter(name => stored.automaticPortfolios!.includes(name))
    : portfolios.filter(name => dataset.accounts.some(account =>
        name === account.name || (name.startsWith(account.name + " (") && /^\d+\)$/.test(name.slice(account.name.length + 2)))));
  const links: PortfolioLink[] = [];
  for (const account of dataset.accounts) {
    const saved = Array.isArray(stored.links) ? stored.links.find(link => link?.key === account.key) : undefined;
    const existing = portfolios.find(name => name === saved?.portfolio && !links.some(link => link.portfolio === name));
    if (existing) {
      links.push({ key: account.key, portfolio: existing });
      continue;
    }
    let name = account.name;
    let suffix = 2;
    while (portfolios.some(p => sameName(p, name))) name = account.name + " (" + suffix++ + ")";
    portfolios.push(name);
    automaticPortfolios.push(name);
    links.push({ key: account.key, portfolio: name });
  }
  const retained = portfolios.filter(name => !automaticPortfolios.includes(name) || links.some(link => link.portfolio === name));
  const previousDefault = stored.defaultPortfolio || "";
  const legacyAccount = dataset.accounts.find(account => account.name === previousDefault);
  const replacementDefault = legacyAccount ? links.find(link => link.key === legacyAccount.key)?.portfolio || "" : "";
  return {
    portfolios: retained,
    links,
    automaticPortfolios: automaticPortfolios.filter(name => retained.includes(name)),
    defaultPortfolio: retained.includes(previousDefault) ? previousDefault : replacementDefault
  };
}

export function mapSandboxPortfolios(dataset: SandboxDataset, state: DemoPortfolioState): SandboxDataset {
  return { ...dataset, accounts: dataset.accounts.map(account => ({
    ...account, name: state.links.find(link => link.key === account.key)?.portfolio || account.name
  })) };
}

export function updateDemoPortfolios(state: DemoPortfolioState, input: unknown) {
  if (!input || typeof input !== "object") throw Error("Invalid portfolio request.");
  const body = input as Record<string, unknown>;
  const next: DemoPortfolioState = { portfolios: [...state.portfolios], links: state.links.map(link => ({ ...link })), defaultPortfolio: state.defaultPortfolio, automaticPortfolios: [...state.automaticPortfolios] };
  const name = typeof body.name === "string" ? body.name.trim() : "";
  const existing = next.portfolios.find(p => sameName(p, name));
  if (body.action === "create") {
    if (!validName(name) || existing) throw Error("Enter a unique live portfolio name (up to 80 characters).");
    next.portfolios.push(name);
  } else if (body.action === "default") {
    if (name && !next.portfolios.includes(name)) throw Error("Choose a saved portfolio.");
    next.defaultPortfolio = name;
  } else if (body.action === "rename") {
    const oldName = next.portfolios.find(p => p === body.portfolio);
    if (!oldName || !validName(name) || (existing && existing !== oldName)) throw Error("Enter a unique live portfolio name.");
    next.portfolios = next.portfolios.map(p => p === oldName ? name : p);
    next.links = next.links.map(link => link.portfolio === oldName ? { ...link, portfolio: name } : link);
    next.automaticPortfolios = next.automaticPortfolios.filter(p => p !== oldName);
    if (next.defaultPortfolio === oldName) next.defaultPortfolio = name;
  } else if (body.action === "link") {
    const link = next.links.find(row => row.key === body.key);
    if (!link || !next.portfolios.includes(name)) throw Error("Choose a Sandbox account and saved portfolio.");
    if (next.links.some(row => row.key !== link.key && row.portfolio === name)) throw Error("That portfolio is already linked to another account.");
    const previous = link.portfolio;
    link.portfolio = name;
    if (previous !== name && next.automaticPortfolios.includes(previous)) {
      next.portfolios = next.portfolios.filter(p => p !== previous);
      next.automaticPortfolios = next.automaticPortfolios.filter(p => p !== previous);
      if (next.defaultPortfolio === previous) next.defaultPortfolio = name;
    }
  } else {
    throw Error("Unknown portfolio action.");
  }
  const value = Buffer.from(JSON.stringify(next)).toString("base64url");
  if (value.length > cookieLimit) throw Error("This browser has too many saved portfolios.");
  return { state: next, value };
}
