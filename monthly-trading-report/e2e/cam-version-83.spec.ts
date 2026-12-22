import { expect, test } from "@playwright/test";

test("Cam Version 83 manages answers and filters Playbook without losing hosted state", async ({ page }) => {
  const login = await page.request.post("/api/login", {
    data: { userId: "cam", password: process.env.E2E_PASSWORD }
  });
  expect(login.ok()).toBe(true);

  const fields = [
    { id: "channel", label: "Channel Type", type: "dropdown", options: ["Wide", "Tight"] },
    { id: "context", label: "Market Context", type: "dropdown", options: ["Strong", "Weak"] }
  ];
  const trade = (id: string, pl: number, risk: number, status: string, channel: string, context: string, date: string) => ({
    id, ticker: id.toUpperCase(), setupId: "setup-1", setup: "Breakout", direction: "Long", status, date, pl, risk,
    analytics: { setupVersion: 1, fieldsSnapshot: structuredClone(fields), custom: { channel, context }, mfe: 2, mae: -1 }
  });
  const state = {
    trades: [
      trade("winner", 200, 100, "Closed", "Wide", "Strong", "2026-06-01"),
      trade("loser", -100, 100, "Closed", "Wide", "Weak", "2026-06-02"),
      trade("open", 0, 100, "Open", "Tight", "Strong", "2026-06-03")
    ],
    setups: [{ id: "setup-1", name: "Breakout", currentVersion: 1, analyticsFields: structuredClone(fields), versions: [{ version: 1, analyticsFields: structuredClone(fields) }] }],
    portfolios: [], tags: { secondary: [{ label: "News" }, "[object Object]"], mistakes: [] }, monthlyReviews: {}, watchlistItems: []
  };
  expect((await page.request.put("/api/cam-journal", { data: { state } })).ok()).toBe(true);

  await page.goto("/cam-journal/index.html");
  await expect(page.locator("main")).toHaveAttribute("aria-busy", "false");
  const nav = (name: string) => page.locator("aside").getByRole("button", { name, exact: true });

  await nav("Playbook").click();
  await page.locator('.multi-check[data-select-id="playbookResult"] .multi-check-button').click();
  await page.locator('.multi-check[data-select-id="playbookResult"]').getByRole("checkbox", { name: "Win", exact: true }).check();
  await expect(page.locator("#playbookCards .playbook-card")).toHaveCount(1);
  await expect(page.locator("#playbookCards")).toContainText("WINNER");
  await page.locator("#resetPlaybookFilters").click();
  await page.locator("#playbookSort").selectOption("rlow");
  await expect(page.locator("#playbookCards .playbook-card").first()).toContainText("LOSER");

  await nav("Setup Analytics").click();
  await page.locator("#crossGroup").selectOption("channel");
  await page.locator("#crossCompare").selectOption("context");
  await expect(page.locator("#crossTable table")).toBeVisible();
  await expect(page.locator("#crossTable")).toContainText("Wide");
  await expect(page.locator("#crossTable")).toContainText("Strong");

  await nav("Setup Builder").click();
  await page.locator("#setupList .editSetupBtn").click();
  await page.locator(".analytics-field-row").first().getByRole("button", { name: "Manage Names / Answers" }).click();
  const dialog = page.locator(".analytics-manage-dialog");
  await dialog.locator(".mgAction").selectOption("merge");
  await dialog.locator(".mgOld").selectOption("Wide");
  await dialog.locator(".mgReplacement").selectOption("Tight");
  page.once("dialog", confirmation => confirmation.accept());
  await dialog.getByRole("button", { name: "Apply" }).click();
  await expect(dialog).not.toBeVisible();

  await expect.poll(async () => {
    const response = await page.request.get("/api/cam-journal");
    const body = await response.json();
    return body.state?.trades?.filter((item: any) => item.analytics?.custom?.channel === "Tight").length;
  }).toBe(3);
  const saved = await (await page.request.get("/api/cam-journal")).json();
  expect(saved.state.setups[0].analyticsFields[0].options).toEqual(["Tight"]);
});
