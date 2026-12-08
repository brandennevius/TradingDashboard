import { expect, test } from "@playwright/test";

test("Cam shares report filters across views while keeping Playbook and setup version filters local", async ({ page }) => {
  const login = await page.request.post("/api/login", {
    data: { userId: "cam", password: process.env.E2E_PASSWORD }
  });
  expect(login.ok()).toBe(true);
  const today = new Date();
  const date = `${today.getFullYear()}-${String(today.getMonth() + 1).padStart(2, "0")}-${String(today.getDate()).padStart(2, "0")}`;
  const base = { date, status: "Closed", direction: "Long", pl: 20, risk: 10 };
  const setup = (name: string) => ({
    id: name.toLowerCase(), name, currentVersion: 2,
    versions: [{ version: 1 }, { version: 2 }]
  });
  const saved = await page.request.put("/api/cam-journal", { data: { state: {
    trades: [
      { ...base, id: "a1", ticker: "ALPHA", setup: "Breakout", grade: "A", analytics: { setupVersion: 1 } },
      { ...base, id: "a2", ticker: "BETA", setup: "Breakout", grade: "B", analytics: { setupVersion: 2 } },
      { ...base, id: "b1", ticker: "GAMMA", setup: "Pullback", grade: "B", risk: "" },
      { ...base, id: "old", ticker: "OLD", setup: "Pullback", date: "2020-01-02", grade: "A", risk: "" },
      { ...base, id: "none", ticker: "NONE", setup: "", grade: "" }
    ],
    setups: [setup("Breakout"), setup("Pullback")]
  } } });
  expect(saved.ok()).toBe(true);
  await page.setViewportSize({ width: 1600, height: 900 });
  await page.goto("/cam-journal/index.html");
  await expect(page.locator("main")).toHaveAttribute("aria-busy", "false");

  const nav = (name: string) => page.locator("aside").getByRole("button", { name, exact: true });
  const picker = (id: string) => page.locator(`.multi-check[data-select-id="${id}"]`);
  const dates = (prefix: string) => page.locator(`[data-date-target="${prefix}StartDate"]`);
  const count = page.locator("#reportTradeCount");
  const cards = page.locator("#playbookCards");
  const analyticsCount = page.locator("#analyticsHealth .stat").filter({
    has: page.getByText("Trades", { exact: true })
  }).locator("strong");

  await picker("reportSetup").getByRole("button").click();
  await picker("reportSetup").getByRole("checkbox", { name: "Breakout", exact: true }).check();
  await expect(count).toHaveText("2");
  await nav("Playbook").click();
  await expect(picker("playbookSetup").getByRole("button")).toHaveText("Breakout");
  await expect(cards.locator(".playbook-card")).toHaveCount(2);
  await expect.poll(() => cards.evaluate(grid => getComputedStyle(grid).gridTemplateColumns.split(" ").length)).toBe(3);

  await dates("playbook").click();
  await page.locator('[data-range="today"]').click();
  await expect(page.locator("#reportStartDate")).toHaveValue(date);
  await expect(page.locator("#logReportEndDate")).toHaveValue(date);
  await expect(page.locator("#analyticsStartDate")).toHaveValue(date);

  await nav("Setup Analytics").click();
  await expect(analyticsCount).toHaveText("2");
  await page.locator("#analyticsVersion").selectOption("1");
  await expect(analyticsCount).toHaveText("1");
  await expect(count).toHaveText("2");
  await expect(cards.locator(".playbook-card")).toHaveCount(2);
  await picker("analyticsSetup").getByRole("button").click();
  await picker("analyticsSetup").getByRole("checkbox", { name: "Pullback", exact: true }).check();
  await expect(page.locator("#analyticsVersion")).toBeDisabled();
  await expect(analyticsCount).toHaveText("3");

  await picker("analyticsGrade").getByRole("button").click();
  await picker("analyticsGrade").getByRole("checkbox", { name: "A", exact: true }).check();
  await picker("analyticsGrade").getByRole("checkbox", { name: "B", exact: true }).check();
  await expect(analyticsCount).toHaveText("3");
  await nav("Playbook").click();
  await expect(picker("playbookGrade").getByRole("button")).toHaveText("2 selected");
  await picker("playbookGrade").getByRole("button").click();
  await picker("playbookGrade").getByRole("checkbox", { name: "B", exact: true }).uncheck();
  await page.locator("#playbookScreenshots").selectOption("yes");
  await expect(cards.locator(".playbook-card")).toHaveCount(0);
  await expect(count).toHaveText("1");
  await nav("Trade Log").click();
  await expect(page.locator("#tradeList tr")).toHaveCount(1);
  await expect(page.locator("#tradeList")).toContainText("ALPHA");
  await nav("Data Health").click();
  await expect(page.locator("#healthMissingRisk")).toHaveText("0");

  await nav("Playbook").click();
  await page.locator("#resetPlaybookFilters").click();
  await expect(page.locator("#playbookScreenshots")).toHaveValue("");
  await expect(dates("playbook")).toHaveText("All start dates");
  await expect(page.locator("#reportStartDate")).toHaveValue("");
  await expect(count).toHaveText("5");
  await expect(analyticsCount).toHaveText("5");
  await expect(cards.locator(".playbook-card")).toHaveCount(5);
  await expect(page.locator("#healthMissingRisk")).toHaveText("2");
});
