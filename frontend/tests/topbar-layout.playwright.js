// Start Vite and open its /favicon.svg in a Playwright CLI session, then run:
// playwright-cli run-code --filename=frontend/tests/topbar-layout.playwright.js
async (page) => {
  const origin = new URL(page.url()).origin;
  let count = 98;
  await page.route("**/api/bootstrap", (route) => route.fulfill({
    json: { client_token: "", version: "test", settings: { theme: "light" } },
  }));
  await page.route("**/api/papers?*", (route) => route.fulfill({
    json: Array.from({ length: count }, (_, index) => ({
      id: `paper-${index}`, title: `Paper ${index}`, input_raw: `paper-${index}`,
      pipeline_state: "completed", reading_status: "unread", reading_progress: 0,
      tags: [], created_at: "2026-01-01", updated_at: "2026-01-01",
    })),
  }));
  await page.route("**/api/discover/feed?*", (route) => route.fulfill({
    json: {
      channel: "all", interests: [], available_venues: [], available_tiers: [], profile_hash: "test",
      llm_available: false, fetched_at: null, stale: false, refreshing: false, source_warnings: [],
      items: Array.from({ length: 8 }, (_, index) => ({
        canonical_key: `discover-${index}`, item_kind: "paper", title: `Discover paper ${index}`,
        primary_org: "Example Lab", year: 2026, authors: [], topics: [], abstract: "An example abstract.",
        sources: [{ source: "alphaxiv", label: "alphaXiv 123", url: null }],
        hot_score: 8 - index, relevance_score: null, local_state: "none", enriched: false,
      })),
    },
  }));

  const canvas = page.locator(".pf-library-canvas");
  const add = page.getByRole("button", { name: "添加论文", exact: true }).and(page.locator(".pf-home-import"));
  const brand = page.locator(".pf-topbar.is-home .pf-topbar-left");
  const logo = brand.getByRole("button", { name: "PaperFlow，返回书库顶部" });
  const geometry = () => page.locator(".pf-topbar").evaluate((bar) => {
    const bounds = (selector) => bar.querySelector(selector)?.getBoundingClientRect();
    const right = bar.querySelector(".pf-topbar-right");
    const island = getComputedStyle(right, "::before");
    return {
      brandRight: bounds(".pf-topbar-left").right,
      navLeft: bounds(".pf-topbar-center").left,
      navRight: bounds(".pf-topbar-center").right,
      addLeft: bounds(".pf-home-import")?.left,
      addRight: bounds(".pf-home-import")?.right,
      searchLeft: bounds(".pf-home-search").left,
      islandInset: parseFloat(island.insetInlineStart),
      islandTransition: island.transitionProperty,
    };
  });

  for (count of [98, 321]) {
    await page.setViewportSize({ width: 433, height: 800 });
    await page.goto(origin);
    await page.getByRole("tab", { name: "书库", exact: true }).getByText(String(count), { exact: true }).waitFor();
    await page.evaluate(() => document.fonts.ready);
    await page.mouse.move(430, 0);
    await page.waitForFunction(() => {
      const brand = document.querySelector(".pf-topbar.is-home .pf-topbar-left");
      return getComputedStyle(brand).opacity === "0.76";
    });
    const brandChrome = await brand.evaluate((element) => {
      const button = getComputedStyle(element.querySelector("button"));
      return [getComputedStyle(element, "::before").content, button.backgroundColor, button.borderTopWidth, button.boxShadow];
    });
    if (brandChrome.join() !== ["none", "rgba(0, 0, 0, 0)", "0px", "none"].join()) {
      throw new Error("Home brand has floating chrome at rest.");
    }
    if (await logo.locator(":scope > .pf-wordmark").count() !== 1 || await logo.locator(".pf-brand-mark").count()) {
      throw new Error("Home brand needs just the Allura wordmark.");
    }
    await brand.getByRole("button").hover();
    await page.waitForFunction(() => getComputedStyle(document.querySelector(".pf-topbar-left")).opacity === "1");
    await canvas.evaluate((element) => { element.scrollTop = 30; });
    await page.locator(".pf-topbar.scrolled").waitFor();
    await page.waitForFunction(() => {
      const bar = document.querySelector(".pf-topbar.is-home.scrolled");
      const brand = bar.querySelector(".pf-topbar-left");
      const style = getComputedStyle(brand);
      return !brand.inert && style.opacity === "0" && style.pointerEvents === "none" &&
        style.transform === "matrix(1, 0, 0, 1, 0, -4)" &&
        getComputedStyle(brand, "::before").content === "none" &&
        [".pf-topbar-center", ".pf-topbar-right"].every(
          (selector) => getComputedStyle(bar.querySelector(selector), "::before").opacity === "1",
        );
    });
    const hidden = await geometry();
    await canvas.evaluate((element) => { element.scrollTop = 170; });
    await add.waitFor();
    await page.waitForFunction(() => {
      const right = document.querySelector(".pf-topbar-right");
      return parseFloat(getComputedStyle(right, "::before").insetInlineStart) === 0;
    });
    const revealed = await geometry();
    if (hidden.navLeft !== revealed.navLeft || hidden.islandInset <= revealed.islandInset ||
        !revealed.islandTransition.includes("inset-inline-start")) {
      throw new Error(`The navigation moved or the glass island did not expand at count ${count}`);
    }
    // Widths below are for the TopBar container, inside the shell insets and borders.
    for (const width of [308, 343, 419, 420, ...Array.from({ length: 115 }, (_, index) => 421 + index), 536]) {
      await page.setViewportSize({ width: width + 12, height: 800 });
      const { brandRight, navLeft, navRight, addLeft, addRight, searchLeft } = await geometry();
      if (!(brandRight <= navLeft && navRight < addLeft && addRight < searchLeft)) {
        throw new Error(`TopBar overlap at ${width}px with ${count} papers`);
      }
    }

    await page.setViewportSize({ width: 1160, height: 800 });
    await canvas.locator(".pf-library-list[data-fan]").waitFor();
    const firstPaper = await canvas.locator(".pf-library-card").first().getAttribute("data-paper-id");
    const top = () => canvas.evaluate((element) => element.scrollTop);
    await canvas.evaluate((element) => { element.scrollTop = 2500; });
    await page.mouse.move(1158, 0);
    await page.waitForFunction(() => {
      const brand = document.querySelector(".pf-topbar.is-home.scrolled .pf-topbar-left");
      return brand && !brand.inert && getComputedStyle(brand).pointerEvents === "auto" &&
        getComputedStyle(brand).opacity === "0.72" && getComputedStyle(brand, "::before").content === "none";
    });
    await logo.hover();
    await page.waitForFunction(() => getComputedStyle(document.querySelector(".pf-topbar-left")).opacity === "1");
    await logo.click();
    if (await top() === 0) throw new Error("PaperFlow jumped to the top without a smooth scroll.");
    await page.waitForFunction((id) => {
      const canvas = document.querySelector(".pf-library-canvas");
      return canvas.scrollTop === 0 && canvas.querySelector("[data-focal] > .pf-library-card")?.dataset.paperId === id;
    }, firstPaper);
  }

  const waitForDiscoverBrand = (hasClearance) => page.waitForFunction((clearance) => {
    const pane = document.querySelector(".pf-center-pane");
    const brand = pane?.querySelector(".pf-topbar.is-discover.scrolled .pf-topbar-left");
    if (!brand || (pane.clientWidth >= 1142) !== clearance) return false;
    const style = getComputedStyle(brand);
    return !brand.inert && style.opacity === (clearance ? "0.72" : "0") &&
      style.pointerEvents === (clearance ? "auto" : "none");
  }, hasClearance);

  await page.setViewportSize({ width: 1440, height: 800 });
  await page.mouse.move(1438, 0);
  await page.getByRole("tab", { name: "发现", exact: true }).click();
  const discover = page.locator(".pf-discover-canvas");
  await discover.locator(".pf-discover-list[data-fan]").waitFor();
  await discover.evaluate((node) => { node.scrollTop = 380; });
  await waitForDiscoverBrand(true);
  await discover.locator("[data-focal] .pf-discover-row-main").click();
  const drawer = page.locator(".pf-discover-drawer:not(.collapsed)");
  await drawer.waitFor();
  await discover.evaluate((node) => { node.scrollTop = 380; });
  await waitForDiscoverBrand(false);

  const drawerColors = [];
  for (const theme of ["light", "dark"]) {
    await page.evaluate((mode) => { document.documentElement.dataset.theme = mode; }, theme);
    drawerColors.push(await drawer.evaluate((panel) => {
      const date = getComputedStyle(panel.querySelector(".pf-discover-drawer-meta .pf-discover-date"));
      const separator = getComputedStyle(panel.querySelector(".pf-discover-sep"));
      const pill = getComputedStyle(panel.querySelector(".pf-discover-signal-pill"));
      if (date.fontSize !== "11px" || separator.fontSize !== "11px" || separator.color !== date.color ||
          date.color === getComputedStyle(panel).color ||
          pill.display !== "flex" || pill.borderRadius !== "999px" || pill.borderTopWidth !== "1px") {
        throw new Error("Discover drawer metadata or source pill lost its styling.");
      }
      return [date.color, pill.backgroundColor];
    }));
  }
  if (drawerColors[0].some((color, index) => color === drawerColors[1][index])) {
    throw new Error("Discover drawer colors did not follow the theme.");
  }

  await page.setViewportSize({ width: 1660, height: 800 });
  await waitForDiscoverBrand(true);
  await page.setViewportSize({ width: 1440, height: 800 });
  await waitForDiscoverBrand(false);
  await drawer.getByRole("button", { name: "关闭论文预览", exact: true }).click();
  await waitForDiscoverBrand(true);
  return "TopBar passed at 120 compact widths and at 1160px. Discover preview obeyed center-pane clearance and retained its metadata styling in light and dark mode.";
}
