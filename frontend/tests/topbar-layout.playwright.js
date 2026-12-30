// Start Vite and open its /favicon.svg in a Playwright CLI session, then run:
// playwright-cli run-code --filename=frontend/tests/topbar-layout.playwright.js
async (page) => {
  page.setDefaultTimeout(10_000);
  const origin = new URL(page.url()).origin;
  const desktopWidths = [1280, 1440, 1920, 2560, 3440];
  const uiUnit = (width) => Math.min(1.3, Math.max(1, 0.7 + width / 4800));
  const near = (actual, expected, label) => {
    if (!Number.isFinite(actual) || Math.abs(actual - expected) > 0.1) {
      throw new Error(`${label}: expected ${expected}px, got ${actual}px`);
    }
  };
  const home = [];
  let count = 98;
  await page.route("**/api/bootstrap", (route) => route.fulfill({
    json: { client_token: "", version: "test", settings: { theme: "light", base_url: "" } },
  }));
  await page.route("**/api/papers?*", (route) => route.fulfill({
    json: Array.from({ length: count }, (_, index) => ({
      id: `paper-${index}`, title: `Paper ${index}`, input_raw: `paper-${index}`,
      pipeline_state: "completed", reading_status: "unread", reading_progress: 0,
      authors: [], tags: [], created_at: "2026-01-01", updated_at: "2026-01-01",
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
  const brand = page.locator(".pf-topbar.is-home .pf-topbar-left");
  const logo = brand.getByRole("button", { name: "PaperFlow，返回书库顶部" });
  const geometry = () => page.locator(".pf-center-pane").evaluate((pane) => {
    const bounds = (selector) => pane.querySelector(selector).getBoundingClientRect();
    const bar = bounds(".pf-topbar");
    const frame = pane.getBoundingClientRect();
    const view = pane.querySelector(".pf-workspace-view:not(.is-exiting)");
    const deck = view.querySelector(":is(.pf-library-deck, .pf-discover-shell)").getBoundingClientRect();
    const search = view.querySelector(":is(.pf-library-ingest, .pf-discover-search)").getBoundingClientRect();
    const ruler = view.querySelector(".pf-fan-ruler")?.getBoundingClientRect();
    return {
      brandRight: bounds(".pf-topbar-left").right,
      navLeft: bounds(".pf-topbar-center").left,
      navRight: bounds(".pf-topbar-center").right,
      actionLeft: bounds(".pf-topbar-right").left,
      paneLeft: frame.left,
      paneWidth: frame.width,
      barLeftGap: bar.left - frame.left - pane.clientLeft,
      barRightGap: frame.right - bar.right - parseFloat(getComputedStyle(pane).borderRightWidth),
      barWidth: bar.width,
      barHeight: bar.height,
      brandInset: bounds(".pf-topbar-left").left - bar.left,
      logoInset: bounds(".pf-topbar .pf-wordmark").left - bar.left,
      logoWidth: bounds(".pf-topbar .pf-wordmark").width,
      actionInset: bar.right - bounds(".pf-topbar-right").right,
      buttonHeight: bounds(".pf-topbar-right .pf-icon-btn").height,
      iconHeight: bounds(".pf-topbar-right .pf-icon-btn svg").height,
      deckWidth: deck.width,
      deckCenter: deck.left + deck.width / 2,
      paneCenter: frame.left + frame.width / 2,
      searchHeight: search.height,
      rulerInset: ruler?.width ? frame.right - ruler.right : null,
    };
  });

  const checkAlignment = async (width) => {
    const g = await geometry();
    if (g.brandRight > g.navLeft || g.navRight >= g.actionLeft ||
        Math.abs(g.deckCenter - g.paneCenter) > 8) {
      throw new Error(`TopBar or deck misaligned at ${width}px with ${count} papers: ${JSON.stringify(g)}`);
    }
    near(g.barLeftGap, 0, `Topbar start at ${width}px`);
    near(g.barRightGap, 0, `Topbar end at ${width}px`);
    return g;
  };

  const checkDesktopDeck = async (width, searchOffset = 0) => {
    const g = await checkAlignment(width);
    const unit = uiUnit(width);
    near(g.paneLeft, 0, `Single-pane left edge at ${width}px`);
    near(g.paneWidth, width, `Single-pane width at ${width}px`);
    near(g.brandInset, 18 * unit, `Brand gutter at ${width}px`);
    near(g.actionInset, 18 * unit, `Actions gutter at ${width}px`);
    near(g.logoWidth, 110 + (unit - 1) * 190, `Logo width at ${width}px`);
    near(g.buttonHeight, 27 * unit, `Action height at ${width}px`);
    near(g.iconHeight, 14 * unit, `Action icon at ${width}px`);
    near(g.deckWidth, 1020 * unit, `Deck width at ${width}px`);
    near(g.deckCenter, g.paneCenter, `Deck center at ${width}px`);
    near(g.searchHeight, 52 * unit - searchOffset, `Search height at ${width}px`);
    if (g.rulerInset === null) throw new Error(`Ruler is missing at ${width}px`);
    near(g.rulerInset, 18 * unit, `Ruler end gutter at ${width}px`);
    const { barWidth, barHeight, logoInset, logoWidth, actionInset, buttonHeight, iconHeight, deckWidth, deckCenter, searchHeight, rulerInset } = g;
    return { viewport: width, barWidth, barHeight, logoInset, logoWidth, actionInset, buttonHeight, iconHeight, deckWidth, deckCenter, searchHeight, rulerInset };
  };

  const checkSplitHeader = async (width) => {
    const { topbar, header, startGap, endGap, barWidth } = await page.evaluate(() => {
      const topbar = document.querySelector(".pf-topbar");
      const header = document.querySelector(".pf-right-rail:not(.collapsed) .pf-right-header");
      const pane = topbar.parentElement;
      const frame = pane.getBoundingClientRect();
      const bar = topbar.getBoundingClientRect();
      const measure = (element) => {
        const { top, height } = element.getBoundingClientRect();
        const icon = element.querySelector(".pf-icon-btn");
        const button = icon.getBoundingClientRect();
        const glyph = icon.querySelector("svg").getBoundingClientRect();
        return { top, height, buttonHeight: button.height, glyphHeight: glyph.height };
      };
      return {
        topbar: measure(topbar), header: measure(header), barWidth: bar.width,
        startGap: bar.left - frame.left - pane.clientLeft,
        endGap: frame.right - bar.right - parseFloat(getComputedStyle(pane).borderRightWidth),
      };
    });
    near(startGap, 0, `Split topbar start at ${width}px`);
    near(endGap, 0, `Split topbar end at ${width}px`);
    for (const key of Object.keys(topbar)) {
      if (topbar[key] !== header[key]) {
        throw new Error(`Split headers do not match at ${width}px: ${JSON.stringify({ topbar, header })}`);
      }
    }
    return { viewport: width, barWidth, ...header };
  };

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
    await page.mouse.move(430, 0);
    await page.locator(".pf-topbar.scrolled").waitFor();
    await page.waitForFunction(() => {
      const bar = document.querySelector(".pf-topbar.is-home.scrolled");
      const brand = bar.querySelector(".pf-topbar-left");
      const style = getComputedStyle(brand);
      return !brand.inert && style.opacity === "0.72" && style.pointerEvents === "auto" &&
        getComputedStyle(brand, "::before").content === "none" &&
        [".pf-topbar-center", ".pf-topbar-right"].every(
          (selector) => getComputedStyle(bar.querySelector(selector), "::before").opacity === "1",
        );
    });
    await canvas.evaluate((element) => { element.scrollTop = 170; });
    await page.locator(".pf-home-island[data-expanded]").waitFor();
    for (const width of [320, 355, 419, 420, ...Array.from({ length: 116 }, (_, index) => 421 + index)]) {
      await page.setViewportSize({ width, height: 800 });
      await checkAlignment(width);
    }

    const desktop = [];
    for (const width of desktopWidths) {
      await page.setViewportSize({ width, height: 900 });
      desktop.push(await checkDesktopDeck(width));
    }
    if (desktop.slice(2).some(({ barHeight }, index) => barHeight <= desktop[index + 1].barHeight)) {
      throw new Error("The topbar did not grow beyond 1440px.");
    }
    if (count === 98) home.push(...desktop);

    await page.setViewportSize({ width: 1160, height: 800 });
    await canvas.locator(".pf-library-list[data-fan]").waitFor();
    await canvas.evaluate((element) => { element.scrollTop = 0; });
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

  await page.setViewportSize({ width: 1440, height: 800 });
  await page.mouse.move(1438, 0);
  await page.getByRole("tab", { name: "发现", exact: true }).click();
  const discover = page.locator(".pf-discover-canvas");
  await discover.locator(".pf-discover-list[data-fan]").waitFor();
  const discovery = [];
  for (const width of desktopWidths) {
    await page.setViewportSize({ width, height: 900 });
    discovery.push(await checkDesktopDeck(width, 4));
  }
  await page.setViewportSize({ width: 1440, height: 800 });
  await discover.evaluate((node) => { node.scrollTop = 380; });
  await page.locator(".pf-topbar.is-discover.scrolled").waitFor();
  await checkAlignment(1440);
  await discover.evaluate((node) => { node.scrollTop = 0; });
  const preview = discover.locator("[data-focal] .pf-discover-row-main").filter({ hasText: "Discover paper 0" });
  await preview.press("Enter");
  const drawer = page.locator(".pf-discover-drawer:not(.collapsed)");
  await drawer.waitFor();
  await discover.evaluate((node) => { node.scrollTop = 380; });
  const split = await checkAlignment(1440);
  if (split.paneWidth >= 1440) throw new Error("The open companion did not narrow the pane.");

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
  await checkAlignment(1660);
  await page.setViewportSize({ width: 1440, height: 800 });
  await checkAlignment(1440);
  await checkSplitHeader(1440);
  await drawer.getByRole("button", { name: "关闭论文预览", exact: true }).click();
  await drawer.waitFor({ state: "hidden" });
  const restored = await checkAlignment(1440);
  if (restored.paneWidth !== 1440) throw new Error("Closing Discover preview did not restore full bleed.");

  const block = (block_id, order_index, kind, en_html, translatable = true) => ({
    paper_id: "paper-0", block_id, order_index, kind, en_html, translatable,
    section_id: "method", section_title: "Method", section_level: 1, dom_tag: kind === "figure" ? "figure" : "p", dom_attrs: {},
    en_text: "", en_plain: "", placeholders: [], status: "draft", version: 1,
  });
  const blocks = [
    block("note", 0, "paragraph", "<p>The reader uses a margin note to comment on this paragraph.</p>"),
    block("figure", 1, "figure", '<figure><svg width="120" height="36"><rect width="120" height="36"/></svg><figcaption>Figure 1. Sample plot.</figcaption></figure>', false),
    block("first", 2, "paragraph", "<p>The first comparison point.</p>"),
    block("second", 3, "paragraph", "<p>The second comparison point.</p>"),
  ];
  const paper = {
    id: "paper-0", title: "Paper 0", input_raw: "paper-0", authors: [], tags: [], collection_ids: [],
    active_mode: "html", available_modes: ["html"], pipeline_state: "completed", total_blocks: blocks.length,
    reading_status: "reading", reading_progress: 0, updated_at: "2026-01-01",
    toc: [{ section_id: "method", title_en: "Method", first_block_id: "note", level: 1 }],
  };
  await page.route("**/api/papers/paper-0", (route) => route.fulfill({ json: paper }));
  await page.route("**/api/papers/paper-0/refresh-card-meta?*", (route) => route.fulfill({ json: paper }));
  await page.route("**/api/papers/paper-0/focus", (route) => route.fulfill({ json: { paper_id: paper.id, items: [] } }));
  await page.route("**/api/papers/paper-0/chat/threads", (route) => route.fulfill({ json: [] }));
  await page.route("**/api/papers/paper-0/blog", (route) => route.fulfill({ json: { blog_md: "Example reading guide." } }));
  await page.route("**/api/papers/paper-0/diagram", (route) => route.fulfill({ json: { paper_id: paper.id } }));
  await page.route("**/api/papers/paper-0/state", (route) => route.fulfill({
    json: { paper, blocks, annotations: [], active_job: null, server_time: "2026-01-01" },
  }));
  await page.route("**/api/papers/paper-0/layout", (route) => route.fulfill({
    json: {
      masthead_style: "centered_academic", block_roles: {}, callouts: [], compact_block_ids: [], layout_version: 2,
      margin_notes: [{ block_id: "note", label: "A margin note that occupies the full width of the available corridor." }],
      groups: [{ kind: "comparison", block_ids: ["first", "second"] }],
    },
  }));
  await page.route("**/api/papers/paper-0/events", (route) => route.fulfill({ status: 204 }));
  await page.goto(new URL("/?paper=paper-0", origin).href);
  await page.locator(".pf-grid-block-toolbar").first().waitFor();
  const dockedToc = page.locator(".pf-toc-slot.is-docked.is-open");
  const pin = page.getByRole("button", { name: "钉住此图表", exact: true });
  await pin.focus();
  await pin.click();
  const dock = page.locator(".pf-pinned-dock-wrap");
  const checkDock = async (width) => {
    const g = await dock.evaluate((node) => {
      const pane = node.closest(".pf-center-pane").getBoundingClientRect();
      const spine = document.querySelector(".pf-manuscript-spine").getBoundingClientRect();
      const { left, right } = node.getBoundingClientRect();
      return { dockInset: pane.right - right, dockGap: spine.left - right, fitsPane: left >= pane.left };
    });
    near(g.dockInset, 48, `Pinned dock end gutter at ${width}px`);
    near(g.dockGap, 6, `Pinned dock clearance from spine at ${width}px`);
    if (!g.fitsPane) throw new Error(`Pinned dock is clipped at ${width}px`);
    return { dockInset: g.dockInset, dockGap: g.dockGap };
  };
  const reader = [];
  for (const width of desktopWidths) {
    await page.setViewportSize({ width, height: 900 });
    await dockedToc.waitFor();
    const g = await page.locator(".pf-center-pane").evaluate((pane) => {
      const bounds = (selector) => pane.querySelector(selector).getBoundingClientRect();
      const center = (rect) => rect.left + rect.width / 2;
      const frame = pane.getBoundingClientRect();
      const bar = bounds(".pf-topbar");
      const toc = bounds(".pf-toc-slot");
      const scroll = pane.querySelector(".pf-reader-scroll");
      const corridor = scroll.getBoundingClientRect();
      const style = getComputedStyle(scroll);
      const canvas = bounds(".paper-canvas");
      const note = bounds(".pf-margin-note");
      const spine = bounds(".pf-manuscript-spine");
      return {
        barInset: bar.left, barWidth: bar.width, tocInset: toc.left - frame.left, tocWidth: toc.width,
        tocSurfaceInset: bounds(".pf-toc-surface").left - frame.left,
        readerStart: corridor.left, readerWidth: corridor.width,
        paddingStart: parseFloat(style.paddingInlineStart), paddingEnd: parseFloat(style.paddingInlineEnd),
        canvasWidth: canvas.width, canvasCenter: center(canvas), readerCenter: center(corridor),
        proseWidth: bounds('.paper-canvas > [data-block-id="note"]').width,
        exhibitWidth: bounds(".paper-canvas > .pf-exhibit-card").width,
        noteWidth: note.width, noteSpineGap: note.width ? spine.left - note.right : null,
        noteVisible: note.width > 0 && getComputedStyle(pane.querySelector(".pf-margin-note")).opacity === "1",
        spineInset: frame.right - spine.right,
      };
    });
    const unit = uiUnit(width);
    const tocWidth = 216 + (unit - 1) * 320;
    const proseWidth = 860 + (unit - 1) * 280;
    const exhibitWidth = 860 + (unit - 1) * 520;
    near(g.barInset, 0, `Reader topbar start at ${width}px`);
    near(g.barWidth, width, `Reader topbar width at ${width}px`);
    near(g.tocInset, 0, `TOC start at ${width}px`);
    near(g.tocSurfaceInset, 0, `TOC surface start at ${width}px`);
    near(g.tocWidth, tocWidth, `TOC width at ${width}px`);
    near(g.readerStart, g.tocWidth, `Reader start at ${width}px`);
    near(g.readerWidth, width - tocWidth, `Reader width at ${width}px`);
    near(g.paddingStart, 0, `Reader inline start padding at ${width}px`);
    near(g.paddingEnd, 0, `Reader inline end padding at ${width}px`);
    near(g.canvasWidth, exhibitWidth + 96, `Paper canvas width at ${width}px`);
    near(g.canvasCenter, g.readerCenter, `Paper canvas center at ${width}px`);
    near(g.proseWidth, proseWidth, `Prose width at ${width}px`);
    near(g.exhibitWidth, exhibitWidth, `Exhibit width at ${width}px`);
    near(g.spineInset, 8, `Spine end gutter at ${width}px`);
    if (width >= 1440) {
      const noteWidth = Math.min(170 * unit, (g.readerWidth - proseWidth) / 2 - 54);
      near(g.noteWidth, noteWidth, `Margin note width at ${width}px`);
      if (!g.noteVisible || g.noteSpineGap < 4) {
        throw new Error(`Margin note is hidden or overlaps spine at ${width}px: ${JSON.stringify(g)}`);
      }
    }
    const { tocInset, tocWidth: measuredToc, readerWidth, canvasWidth, canvasCenter, proseWidth: measuredProse,
      exhibitWidth: measuredExhibit, noteWidth, noteSpineGap, spineInset } = g;
    reader.push({ viewport: width, tocInset, tocWidth: measuredToc, readerWidth, canvasWidth, canvasCenter,
      proseWidth: measuredProse, exhibitWidth: measuredExhibit, noteWidth, noteSpineGap, spineInset, ...await checkDock(width) });
  }
  await page.getByRole("button", { name: "收起已钉图表浮窗", exact: true }).click();
  for (const width of desktopWidths) {
    await page.setViewportSize({ width, height: 900 });
    await checkDock(width);
  }

  await page.emulateMedia({ reducedMotion: "no-preference" });
  const tocExit = await dockedToc.locator(".pf-toc-surface").evaluate(async (surface) => {
    await Promise.all(surface.getAnimations().map((animation) => animation.finished));
    const x = () => surface.getBoundingClientRect().x;
    const open = x();
    document.querySelector('button[aria-controls="reader-toc"]').click();
    await new Promise(requestAnimationFrame);
    const animations = surface.getAnimations();
    for (const animation of animations) {
      animation.pause();
      animation.currentTime = animation.effect.getTiming().duration / 2;
    }
    const mid = x();
    const opacity = Number(getComputedStyle(surface).opacity);
    for (const animation of animations) animation.finish();
    return { open, mid, closed: x(), opacity };
  });
  if (tocExit.mid !== tocExit.open || tocExit.closed !== tocExit.open || !(tocExit.opacity > 0 && tocExit.opacity < 1)) {
    throw new Error(`Docked TOC jumped or did not fade in place: ${JSON.stringify(tocExit)}`);
  }
  const closedCanvas = await page.locator(".paper-canvas").boundingBox();
  near(closedCanvas.x + closedCanvas.width / 2, 3440 / 2, "Paper canvas center with TOC closed");

  const gridGeometry = () => page.locator(".pf-grid-block-toolbar").evaluateAll((toolbars) => {
    const reader = toolbars[0].closest(".pf-reader-scroll").getBoundingClientRect();
    const spine = document.querySelector(".pf-manuscript-spine").getBoundingClientRect();
    const boxes = toolbars.flatMap((toolbar) => [toolbar, ...toolbar.querySelectorAll("button")])
      .map((element) => element.getBoundingClientRect());
    return {
      readerWidth: reader.width,
      spineGap: Math.min(...boxes.map(({ right }) => spine.left - right)),
      clipped: boxes.some(({ left, right }) => left < reader.left || right > reader.right),
    };
  });
  const tocToggle = page.locator('button[aria-controls="reader-toc"]');
  const grid = [];
  for (const width of [990, 1024, 1063, 1064, 1103, 1179, 1180, 1206, 1279, 1280]) {
    await page.setViewportSize({ width, height: 900 });
    await page.locator(width < 1180 ? ".pf-toc-slot.is-drawer" : ".pf-toc-slot.is-docked").waitFor({ state: "attached" });
    for (const open of width < 1180 ? [false] : [true, false]) {
      if (open !== (await tocToggle.getAttribute("aria-expanded") === "true")) await tocToggle.click();
      await page.locator(`.pf-toc-slot${open ? ".is-open" : ":not(.is-open)"}`).waitFor({ state: "attached" });
      const g = await gridGeometry();
      if (g.spineGap < 0 || g.clipped) {
        throw new Error(`Grid toolbar does not fit at ${width}px with TOC ${open ? "open" : "closed"}: ${JSON.stringify(g)}`);
      }
      grid.push({ viewport: width, tocOpen: open, ...g });
    }
  }

  await page.getByRole("button", { name: "展开右侧边栏", exact: true }).click();
  const splitHeaders = [];
  for (const width of desktopWidths) {
    await page.setViewportSize({ width, height: 900 });
    splitHeaders.push(await checkSplitHeader(width));
  }
  const resizer = page.getByRole("separator", { name: "调整右侧边栏宽度" });
  const gutters = [];
  for (const width of [775, 779, 800, 899, 900, 1000, 1066, 1067]) {
    await page.setViewportSize({ width, height: 900 });
    const { inset, maxWidth, expected } = await resizer.evaluate(async (element) => {
      await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      const style = getComputedStyle(element.closest(".pf-app"));
      const inset = parseFloat(style.columnGap);
      const gutter = inset + parseFloat(style.paddingLeft) + parseFloat(style.paddingRight);
      return { inset, maxWidth: Number(element.getAttribute("aria-valuemax")), expected: Math.max(320, Math.floor(innerWidth - 440 - gutter)) };
    });
    if (maxWidth !== expected) throw new Error(`Resize limit at ${width}px is ${maxWidth}px with a ${inset}px inset, expected ${expected}px`);
    gutters.push({ viewport: width, inset, maxWidth });
  }
  return { home, discovery, reader, tocExit, grid, splitHeaders, gutters };
}
