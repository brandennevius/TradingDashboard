import { test, expect, type Locator, type Page } from "@playwright/test";

const prices = { open: 100, high: 104, low: 99, close: 102, volume: 5000 };
const daily = ["2026-09-01", "2026-09-02", "2026-09-03"].map(time => ({ time, ...prices }));
const hourly = ["2026-09-01T13:30:00Z", "2026-09-01T14:30:00Z", "2026-09-01T15:30:00Z", "2026-09-02T13:30:00Z"].map(time => ({ time, ...prices }));
const fourHourly = ["2026-09-01T12:00:00Z", "2026-09-01T16:00:00Z", "2026-09-02T12:00:00Z"].map(time => ({ time, ...prices }));

async function selectInterval(page: Page, chart: Locator, label: string, timeframe: string) {
  const loaded = page.waitForResponse(response => response.url().includes("/api/market-data/CHART?")
    && new URL(response.url()).searchParams.get("timeframe") === timeframe);
  await chart.getByRole("button", { name: label, exact: true }).click();
  expect((await loaded).ok()).toBe(true);
  await expect(chart.getByRole("status")).toHaveCount(0);
  await expect(chart.locator(".trade-price-chart-canvas canvas").first()).toBeVisible();
}

async function openTrade(page: Page) {
  expect((await page.request.post("/api/login", { data: { userId: "branden", password: process.env.E2E_PASSWORD } })).ok()).toBe(true);
  const response = await page.request.post("/api/trades", { data: {
    symbol: "CHART", entryDate: "2026-09-01", exitDate: "2026-09-02", status: "WIN",
    avgEntry: 100, exitPrice: 102, stopPrice: 99, takeProfitPrice: 104, shares: 10, risk: 10, pnl: 20
  } });
  expect(response.ok()).toBe(true);
  const { trade } = await response.json();
  await page.goto(`/journal/branden/dashboard?tradeId=${trade.id}`);
  await expect(page.getByRole("heading", { name: "#CHART", exact: true })).toBeVisible({ timeout: 45_000 });
  return page.locator(".trade-price-chart");
}

test("trade detail displays an excursion provider error and a failed API request", async ({ page }) => {
  test.setTimeout(120_000);
  const excursionRoute = "**/api/trades/*/excursion";
  await page.route(excursionRoute, route => route.fulfill({ json: {
    excursion: { status: "UNAVAILABLE", reason: "Alpaca market-data request returned HTTP 403." }
  } }));
  await openTrade(page);
  const status = page.locator(".trade-excursion-strip").getByRole("status");
  await expect(status).toHaveText("Excursion data unavailable. Alpaca market-data request returned HTTP 403.");

  await page.unroute(excursionRoute);
  await page.route(excursionRoute, route => route.fulfill({ status: 500, json: { error: "Database error" } }));
  await page.reload();
  await expect(status).toHaveText("Excursion data unavailable. The excursion request failed (HTTP 500).");
});

test("individual trade charts render hourly timestamps, switch intervals and maximize without errors", async ({ page }, testInfo) => {
  test.setTimeout(120_000); // The first trade page can require a cold Next.js compilation.
  const errors: string[] = [];
  const requested: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.route("**/api/market-data/CHART?*", route => {
    const timeframe = new URL(route.request().url()).searchParams.get("timeframe")!;
    requested.push(timeframe);
    return route.fulfill({ json: { symbol: "CHART", timeframe, provider: "yahoo",
      candles: timeframe === "1h" ? hourly : timeframe === "4h" ? fourHourly : daily } });
  });
  const chart = await openTrade(page);
  await expect(chart.getByText("Loading CHART candles...")).toHaveCount(0);
  await expect(chart.locator(".trade-price-chart-canvas canvas").first()).toBeVisible();
  await selectInterval(page, chart, "1H", "1h");
  await selectInterval(page, chart, "4H", "4h");
  await chart.getByRole("button", { name: "Maximize", exact: true }).click();
  const dialog = page.getByRole("dialog", { name: "CHART full screen chart" });
  await expect(dialog.locator(".trade-price-chart-canvas canvas").first()).toBeVisible();
  await selectInterval(page, dialog, "1H", "1h");
  await page.screenshot({ path: testInfo.outputPath("trade-intraday-fullscreen.png") });
  await dialog.getByRole("button", { name: "Close", exact: true }).click();
  await selectInterval(page, chart, "1D", "1d");
  await selectInterval(page, chart, "1W", "1wk");
  await selectInterval(page, chart, "1M", "1mo");
  expect(requested).toEqual(expect.arrayContaining(["1h", "4h", "1d", "1wk", "1mo"]));
  await page.screenshot({ path: testInfo.outputPath("trade-chart.png") });
  expect(errors).toEqual([]);
});

test("failed and empty intraday requests leave a usable page and can recover", async ({ page }) => {
  test.setTimeout(120_000);
  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  let hourlyAttempt = 0;
  await page.route("**/api/market-data/CHART?*", async route => {
    const timeframe = new URL(route.request().url()).searchParams.get("timeframe");
    if (timeframe === "1h") {
      hourlyAttempt++;
      if (hourlyAttempt === 1) return route.abort("failed");
      if (hourlyAttempt === 2) return route.fulfill({ status: 502, json: { error: "Hourly data temporarily unavailable." } });
      return route.fulfill({ json: { candles: hourly } });
    }
    return route.fulfill({ json: { candles: timeframe === "4h" ? [] : daily } });
  });
  const chart = await openTrade(page);
  await expect(chart.getByRole("status")).toHaveCount(0);
  await chart.getByRole("button", { name: "1H", exact: true }).click();
  await expect(chart.getByRole("alert")).toBeVisible();
  await expect(chart.getByRole("status")).toHaveCount(0);
  await chart.getByRole("button", { name: "Retry chart", exact: true }).click();
  await expect(chart.getByRole("alert")).toContainText("Hourly data temporarily unavailable.");
  await chart.getByRole("button", { name: "Retry chart", exact: true }).click();
  await expect(chart.getByRole("alert")).toHaveCount(0);
  await expect(chart.getByRole("status")).toHaveCount(0);
  await expect(chart.locator("canvas").first()).toBeVisible();
  await chart.getByRole("button", { name: "4H", exact: true }).click();
  await expect(chart.getByRole("alert")).toContainText("No CHART candles are available for this interval.");
  await expect(chart.getByRole("status")).toHaveCount(0);
  await expect(chart.locator("canvas")).toHaveCount(0);
  await selectInterval(page, chart, "1D", "1d");
  expect(errors).toEqual([]);
});

test("drawing tools keep candles visible on hover and place annotations in normal and fullscreen charts", async ({ page }, testInfo) => {
  test.setTimeout(120_000);
  await page.route("**/api/market-data/CHART?*", route => route.fulfill({ json: { candles: hourly } }));
  const chart = await openTrade(page);
  await expect(chart.getByRole("status")).toHaveCount(0);
  await expect(chart.locator("canvas").first()).toBeVisible();
  await selectInterval(page, chart, "1H", "1h");

  async function checkTools(scope: Locator, mode: string) {
    for (const [label, tool] of [["Horizontal", "horizontal"], ["Trendline", "trendline"], ["Callout", "callout"]]) {
      await scope.getByRole("button", { name: label, exact: true }).click();
      const layer = scope.getByRole("button", { name: `Place ${tool} drawing`, exact: true });
      await layer.hover({ position: { x: 160, y: 150 } });
      // An opaque button hover background can hide a canvas that is otherwise "visible".
      await expect(layer).toHaveCSS("background-color", "rgba(0, 0, 0, 0)");
      await expect(layer).toHaveCSS("box-shadow", "none");
      await expect(layer).toHaveCSS("transform", "none");
      if (tool === "callout") page.once("dialog", dialog => dialog.accept("Chart note"));
      await layer.click({ position: { x: 160, y: 150 } });
      if (tool === "trendline") await layer.click({ position: { x: 240, y: 100 } });
      await expect(layer).toHaveCSS("background-color", "rgba(0, 0, 0, 0)");
      const annotation = tool === "callout" ? layer.locator(".chart-callout text") : layer.locator(`.chart-drawing-line.${tool}`);
      await expect(annotation).toHaveCount(1);
      if (tool === "callout") await expect(annotation).toHaveText("Chart note");
      if (tool === "horizontal") {
        await scope.locator(".trade-price-chart-surface").screenshot({ path: testInfo.outputPath(`drawing-hover-${mode}.png`) });
      }
      // Moving off and back must leave the overlay transparent and drawings intact.
      await scope.getByRole("button", { name: label, exact: true }).hover();
      await expect(layer).toHaveCSS("background-color", "rgba(0, 0, 0, 0)");
      await layer.hover({ position: { x: 180, y: 170 } });
      await expect(layer).toHaveCSS("background-color", "rgba(0, 0, 0, 0)");
      await scope.getByRole("button", { name: "Clear", exact: true }).click();
      await expect(annotation).toHaveCount(0);
      await scope.getByRole("button", { name: label, exact: true }).click();
    }
  }

  await checkTools(chart, "normal");
  await chart.getByRole("button", { name: "Maximize", exact: true }).click();
  const fullscreen = page.getByRole("dialog", { name: "CHART full screen chart", exact: true });
  await checkTools(fullscreen, "fullscreen");
  await fullscreen.getByRole("button", { name: "Close", exact: true }).click();
});
