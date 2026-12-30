// Start Vite and open its /favicon.svg in a Playwright CLI session, then run:
// playwright-cli run-code --filename=frontend/tests/topbar-layout.playwright.js
async (page) => {
  page.setDefaultTimeout(10_000);
  const origin = new URL(page.url()).origin;
  const desktopWidths = [1280, 1440, 1920, 2560, 3440];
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
    const stage = bounds(".pf-topbar");
    const frame = pane.getBoundingClientRect();
    const deck = bounds(".pf-workspace-view:not(.is-exiting) :is(.pf-library-deck, .pf-discover-shell)");
    return {
      brandRight: bounds(".pf-topbar-left").right,
      navLeft: bounds(".pf-topbar-center").left,
      navRight: bounds(".pf-topbar-center").right,
      actionLeft: bounds(".pf-topbar-right").left,
      paneWidth: frame.width,
      stageWidth: stage.width,
      stageCenter: stage.left + stage.width / 2,
      deckWidth: deck.width,
      deckCenter: deck.left + deck.width / 2,
      paneCenter: frame.left + frame.width / 2,
    };
  });

  const checkAlignment = async (width) => {
    const g = await geometry();
    if (g.brandRight > g.navLeft || g.navRight >= g.actionLeft ||
        Math.abs(g.stageCenter - g.paneCenter) > 1 || Math.abs(g.deckCenter - g.paneCenter) > 8) {
      throw new Error(`TopBar or deck misaligned at ${width}px with ${count} papers: ${JSON.stringify(g)}`);
    }
    return g;
  };

  const checkSplitHeader = async (width) => {
    const heights = await page.evaluate(() => {
      const topbar = document.querySelector(".pf-topbar");
      const header = document.querySelector(".pf-right-rail:not(.collapsed) .pf-right-header");
      const measure = (element) => {
        const { top, height } = element.getBoundingClientRect();
        const icon = element.querySelector(".pf-icon-btn");
        const button = icon.getBoundingClientRect();
        const glyph = icon.querySelector("svg").getBoundingClientRect();
        return { top, height, buttonHeight: button.height, glyphHeight: glyph.height };
      };
      return { topbar: measure(topbar), header: measure(header) };
    });
    for (const key of Object.keys(heights.topbar)) {
      if (heights.topbar[key] !== heights.header[key]) {
        throw new Error(`Split headers do not match at ${width}px: ${JSON.stringify(heights)}`);
      }
    }
    return { viewport: width, ...heights.header };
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
      const frame = await checkAlignment(width);
      const expectedStage = Math.min(width, 1440 * Math.min(1.3, Math.max(1, 0.7 + width / 4800)));
      if (frame.paneWidth !== width || Math.abs(frame.stageWidth - expectedStage) > 0.1) {
        throw new Error(`Expected a ${expectedStage}px stage at ${width}px: ${JSON.stringify(frame)}`);
      }
      desktop.push(frame);
    }
    if (!(desktop[1].deckWidth < desktop[2].deckWidth && desktop[2].deckWidth < desktop[3].deckWidth)) {
      throw new Error("The deck did not grow across desktop widths.");
    }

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
  if (split.paneWidth >= 1440 || split.stageWidth >= 1440) throw new Error("The open companion did not narrow the stage.");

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
  const checkDock = (width) => dock.evaluate((node, viewport) => {
    const stage = document.querySelector(".pf-topbar").getBoundingClientRect();
    const spine = document.querySelector(".pf-manuscript-spine").getBoundingClientRect();
    const { left, right } = node.getBoundingClientRect();
    if (left < stage.left || right > stage.right || right > spine.left) {
      throw new Error(`Pinned dock crosses the stage or spine at ${viewport}px: ${left}–${right}, spine at ${spine.left}`);
    }
    return spine.left - right;
  }, width);
  const reader = [];
  for (const width of desktopWidths) {
    await page.setViewportSize({ width, height: 900 });
    await dockedToc.waitFor();
    const note = await page.locator(".pf-margin-note").evaluate((node) => {
      const scroll = node.closest(".pf-reader-scroll");
      const style = getComputedStyle(scroll);
      const { width, right } = node.getBoundingClientRect();
      return {
        noteWidth: width, proseWidth: node.parentElement.getBoundingClientRect().width,
        stageWidth: document.querySelector(".pf-topbar").getBoundingClientRect().width,
        readerWidth: scroll.getBoundingClientRect().width - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight),
        spineGap: width ? document.querySelector(".pf-manuscript-spine").getBoundingClientRect().left - right : null,
      };
    });
    if ((width >= 1440 && (!note.noteWidth || note.spineGap < 0)) || (width === 2560 && note.noteWidth < 140)) {
      throw new Error(`Margin note has insufficient space at ${width}px: ${JSON.stringify(note)}`);
    }
    reader.push({ viewport: width, ...note, dockGap: await checkDock(width) });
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
  if (!(tocExit.mid > tocExit.closed && tocExit.mid < tocExit.open && tocExit.opacity > 0 &&
      tocExit.opacity < 1 && Math.abs(tocExit.open - tocExit.closed - 18) < 0.1)) {
    throw new Error(`Docked TOC jumped or did not fade in place: ${JSON.stringify(tocExit)}`);
  }

  const grid = [];
  for (const width of [990, 1024, 1063, 1064, 1103, 1179, 1180, 1206, 1279, 1280]) {
    await page.setViewportSize({ width, height: 900 });
    await page.locator(width < 1180 ? ".pf-toc-slot.is-drawer" : ".pf-toc-slot.is-docked").waitFor();
    const geometry = await page.locator(".pf-grid-block-toolbar").first().evaluate((toolbar) => {
      const { left, right } = toolbar.getBoundingClientRect();
      const reader = toolbar.closest(".pf-reader-scroll").getBoundingClientRect();
      const spine = document.querySelector(".pf-manuscript-spine").getBoundingClientRect();
      return { readerWidth: reader.width, spineGap: spine.left - right, clipped: left < reader.left || right > reader.right };
    });
    if (geometry.spineGap < 0 || geometry.clipped) throw new Error(`Grid toolbar does not fit at ${width}px: ${JSON.stringify(geometry)}`);
    grid.push({ viewport: width, ...geometry });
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
  return { home: "120 compact widths and five desktop widths passed for both paper counts",
    discover: "Split alignment, metadata and theme styles passed", reader, tocExit, grid, splitHeaders, gutters };
}
