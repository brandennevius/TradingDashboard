export const HISTORICAL_PORTFOLIO_PREFIX = "History / ";

export function isHistoricalPortfolio(name: string) {
  return name.startsWith(HISTORICAL_PORTFOLIO_PREFIX);
}

export function matchesPortfolioScope(name: string, selected: string) {
  return selected ? name === selected : !isHistoricalPortfolio(name);
}
