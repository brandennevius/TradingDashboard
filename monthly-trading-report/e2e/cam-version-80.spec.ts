import { expect, test } from "@playwright/test";

test("Cam's hosted journal applies shared dates, compares R, filters Playbook and saves manual risk", async ({ page }) => {
  const login = await page.request.post("/api/login", {
    data: { userId: "cam", password: process.env.E2E_PASSWORD }
  });
  expect(login.ok()).toBe(true);
  const today = new Date();
  const date = `${today.getFullYear()}-${String(today.getMonth() + 1).padStart(2, "0")}-${String(today.getDate()).padStart(2, "0")}`;
  const field = { id: "trigger", label: "Trigger confirmed", type: "yesno", options: [] };
  const base = { date, setup: "Sample", status: "Closed", direction: "Long", entry: 100, size: 10, risk: 20, riskDistance: 1.25, stop: 98.5 };
  const saved = await page.request.put("/api/cam-journal", { data: { state: {
    trades: [
      { ...base, id: "win", ticker: "WIN", pl: 40, secondaryTag: "Breakout",
        analytics: { mfe: 4, mae: -1, custom: { trigger: "yes" }, fieldsSnapshot: [field] } },
      { ...base, id: "loss", ticker: "LOSS", pl: -20, secondaryTag: "Fade",
        analytics: { mfe: "", mae: "", custom: { trigger: "no" }, fieldsSnapshot: [field] } },
      { ...base, id: "open", ticker: "OPEN", status: "Open", pl: 0, secondaryTag: "Fade" },
      { ...base, id: "none", ticker: "NONE", setup: "Other", pl: 20 },
      { ...base, id: "old", ticker: "OLD", date: "2020-01-02", pl: 200, risk: "", setup: "Sample" }
    ],
    setups: [{ id: "sample", name: "Sample", currentVersion: 1, analyticsFields: [field] }],
    tags: { secondary: [{ id: "breakout", name: "Breakout" }, { id: "fade", name: "Fade" }], mistakes: [] }
  } } });
  expect(saved.ok()).toBe(true);
  await page.goto("/cam-journal/index.html");
  await expect(page.locator("main")).toHaveAttribute("aria-busy", "false");

  const nav = (name: string) => page.locator("aside").getByRole("button", { name, exact: true });
  const setupPicker = (id: string) => page.locator(`.multi-check[data-select-id="${id}"]`);
  const analyticsSetup = setupPicker("analyticsSetup");
  await nav("Setup Analytics").click();
  await analyticsSetup.getByRole("button").click();
  await analyticsSetup.getByRole("checkbox", { name: "Sample", exact: true }).check();
  await analyticsSetup.getByRole("button").click();
  await page.locator('[data-date-target="analyticsStartDate"]').click();
  await page.locator('[data-range="today"]').click();
  for (const prefix of ["analytics", "report", "logReport", "playbook"]) {
    await expect(page.locator(`#${prefix}StartDate`)).toHaveValue(date);
    await expect(page.locator(`#${prefix}EndDate`)).toHaveValue(date);
  }
  const stat = (label: string) => page.locator("#analyticsHealth .stat")
    .filter({ has: page.getByText(label, { exact: true }) }).locator("strong");
  await expect(stat("Trades")).toHaveText("3");
  await expect(stat("Win Rate")).toHaveText("50.0%");
  await expect(stat("Avg Winning R")).toHaveText("2.00R");
  await expect(stat("Avg Losing R")).toHaveText("-1.00R");
  await expect(stat("Win/Loss Ratio")).toHaveText("2.00x");
  await expect(stat("Total R")).toHaveText("1.00R");
  await expect(stat("Avg MFE")).toHaveText("4.00R");
  await expect(stat("Avg MAE")).toHaveText("-1.00R");
  await analyticsSetup.getByRole("button").click();
  await analyticsSetup.getByRole("checkbox", { name: "Sample", exact: true }).uncheck();
  await analyticsSetup.getByRole("checkbox", { name: "No Setup", exact: true }).check();
  await expect(stat("Trades")).toHaveText("1");
  await nav("Data Health").click();
  await expect(page.locator("#healthMissingRisk")).toHaveText("0");
  await nav("Trade Log").click();
  await expect(page.locator("#tradeList tr")).toHaveCount(1);
  await expect(page.locator("#tradeList")).toContainText("NONE");
  const logSetup = setupPicker("logReportSetup");
  await logSetup.getByRole("button").click();
  await logSetup.getByRole("checkbox", { name: "No Setup", exact: true }).uncheck();
  await expect(page.locator("#tradeList tr")).toHaveCount(4);
  const secondary = page.locator('#tradeLogView [data-sort-key="secondary"]');
  await secondary.click();
  await expect(page.locator("#tradeList tr").first()).toContainText("NONE");
  await secondary.click();
  await expect(page.locator("#tradeList tr").first().locator("td").last()).toHaveText("Fade");

  await nav("Playbook").click();
  await page.locator("#playbookAnalyticsField").selectOption("trigger");
  await page.locator("#playbookAnalyticsAnswer").selectOption("yes");
  await expect(page.locator(".playbook-card h3")).toHaveText(["WIN"]);
  const tags = page.locator('.multi-check[data-select-id="playbookSecondary"]');
  await tags.getByRole("button").click();
  const fade = tags.getByRole("checkbox", { name: "Fade", exact: true });
  await fade.check();
  await expect(page.locator(".playbook-card")).toHaveCount(0);
  await fade.uncheck();

  await nav("Dashboard").click();
  await page.locator("#resetReportFilters").click();
  await expect(page.locator("#analyticsStartDate")).toHaveValue("");
  await expect(page.locator("#analyticsEndDate")).toHaveValue("");

  await nav("Trade Log").click();
  await page.locator("#tradeList").getByText("WIN", { exact: true }).click();
  await page.locator("#editRisk").fill("30");
  await expect.poll(async () => Number(await page.locator("#editStop").inputValue())).toBe(98.5);
  await expect.poll(async () => Number(await page.locator("#editRiskDistance").inputValue())).toBe(1.25);
  await page.locator("#calcStopBtn").click();
  await expect(page.locator("#editStop")).toHaveValue("97.000");
  await expect(page.locator("#editRiskDistance")).toHaveValue("3.000");
  await page.locator("#editStop").fill("98.125");
  await page.locator("#editRiskDistance").fill("1.375");
  const remoteSave = page.waitForResponse(response => response.url().endsWith("/api/cam-journal") && response.request().method() === "PUT");
  await page.locator("#tradeDialog").getByRole("button", { name: "Save Changes", exact: true }).first().click();
  expect((await remoteSave).ok()).toBe(true);
  await page.reload();
  await expect(page.locator("main")).toHaveAttribute("aria-busy", "false");
  await nav("Trade Log").click();
  await page.locator("#tradeList").getByText("WIN", { exact: true }).click();
  await expect.poll(async () => Number(await page.locator("#editStop").inputValue())).toBe(98.125);
  await expect.poll(async () => Number(await page.locator("#editRiskDistance").inputValue())).toBe(1.375);
});
