// Start Vite and open /favicon.svg in a Playwright CLI session, then run:
// playwright-cli run-code --filename=frontend/tests/reader-table-layout.playwright.js
async (page) => {
  const url = new URL("/__reader_table_layout__", page.url()).href;
  const cell = (content, align = "top") => `<td class="ltx_td ltx_align_${align}">
    <span class="ltx_inline-block" style="width:23.7pt"><span class="ltx_minipage" style="width:345pt">${content}</span></span>
  </td>`;
  const longText = "The comparison includes results from several independent cohorts and repeated trials. ".repeat(12);
  const numeric = '<table class="ltx_tabular"><tbody><tr><td>1</td><td>12.3</td></tr></tbody></table>';
  const transformed = (table, transform = "translate(-100pt,10pt) scale(0.63)") => `
    <div class="ltx_transformed_outer" style="width:345pt;height:31pt">
      <span class="ltx_transformed_inner" style="transform:${transform}"><div class="pf-scroll-x">${table}</div></span>
    </div>`;
  await page.route(url, (route) => route.fulfill({
    contentType: "text/html",
    body: `<!doctype html><meta charset="utf-8">
      <link rel="stylesheet" href="/src/styles/tokens.css">
      <link rel="stylesheet" href="/src/styles/primitives.css">
      <link rel="stylesheet" href="/src/styles/paper-canvas.css">
      <article class="paper-canvas">
        <div id="prose" class="pf-scroll-x"><table class="ltx_tabular"><tbody>
          <tr>${cell('<span style="font-size:80%">12 Feb 2026</span>')}${cell(longText, "middle")}
            ${cell("Result", "bottom")}${cell("First cohort")}${cell("Analysis")}</tr>
          <tr>${cell("2 Jun 2026")}${cell("Second cohort")}${cell("Control")}${cell("Third cohort")}${cell("Notes")}</tr>
        </tbody></table></div>
        <div id="span-table" class="pf-scroll-x"><span class="ltx_tabular"><span class="ltx_tbody">
          <span class="ltx_tr"><span class="ltx_td ltx_align_top"><span class="ltx_minipage" style="width:80pt">Span-table prose</span></span></span>
        </span></span></div>
        <div id="compact">${numeric}</div>
        <div id="scaled">${transformed(numeric)}</div>
        <div id="rotated">${transformed(numeric, "scale(0.63) rotate(4deg)")}</div>
        <div id="equation" data-block-kind="equation">${transformed(`
          <table class="ltx_tabular ltx_eqn_table"><tbody><tr>${cell("x + y")}</tr></tbody></table>
        `)}</div>
      </article>`,
  }));
  await page.setViewportSize({ width: 1100, height: 840 });
  await page.goto(url);
  await page.locator("#prose table").waitFor();

  const desktop = await page.evaluate(() => {
    const prose = document.querySelector("#prose table");
    const [top, middle, bottom] = prose.rows[0].cells;
    const range = document.createRange();
    range.selectNodeContents(top.querySelector(".ltx_minipage > span"));
    const style = (selector) => getComputedStyle(document.querySelector(selector));
    const width = (selector) => document.querySelector(selector).getBoundingClientRect().width;
    return {
      proseWidth: width("#prose table"), frameWidth: width("#prose"),
      dateLines: range.getClientRects().length,
      align: [top, middle, bottom].map((cell) => getComputedStyle(cell).verticalAlign),
      padding: getComputedStyle(top).padding,
      borders: [...prose.rows].map((row) => getComputedStyle(row).borderBottomWidth),
      wrappers: [...top.querySelectorAll(".ltx_inline-block, .ltx_minipage")].map((box) => [
        getComputedStyle(box).display, getComputedStyle(box).maxWidth, box.getBoundingClientRect().width,
      ]),
      spanWidth: width("#span-table .ltx_tabular"),
      spanAlign: style("#span-table .ltx_td").verticalAlign,
      compactWidth: width("#compact table"), scaledWidth: width("#scaled table"),
      scaledTransform: style("#scaled .ltx_transformed_inner").transform,
      rotatedTransform: style("#rotated .ltx_transformed_inner").transform,
      equationTransform: style("#equation .ltx_transformed_inner").transform,
      equationAlign: style("#equation td").verticalAlign,
      equationWrapper: style("#equation .ltx_minipage").display,
    };
  });
  if (desktop.proseWidth !== 860 || desktop.proseWidth !== desktop.frameWidth || desktop.dateLines !== 1 ||
      desktop.align.join() !== "top,middle,bottom" || desktop.padding !== "9px 12px" ||
      desktop.borders.join() !== "1px,0px" || desktop.wrappers.some(([display, maxWidth, width]) =>
        display !== "block" || maxWidth !== "none" || width < 50 || width > 160
      )) {
    throw new Error(`Prose table layout regressed: ${JSON.stringify(desktop)}`);
  }
  if (desktop.spanWidth !== desktop.frameWidth || desktop.spanAlign !== "top" ||
      desktop.compactWidth >= desktop.frameWidth / 2 || desktop.scaledWidth !== desktop.compactWidth ||
      desktop.scaledTransform !== "none" || desktop.rotatedTransform === "none" ||
      desktop.equationTransform === "none" || desktop.equationAlign !== "middle" || desktop.equationWrapper !== "inline-block") {
    throw new Error(`Span, compact, transformed, or equation table layout regressed: ${JSON.stringify(desktop)}`);
  }

  await page.setViewportSize({ width: 390, height: 840 });
  const scroll = await page.locator("#prose").evaluate((frame) => {
    frame.scrollLeft = frame.scrollWidth;
    return { width: frame.clientWidth, scrollWidth: frame.scrollWidth, scrollLeft: frame.scrollLeft };
  });
  if (scroll.width > 390 || scroll.scrollWidth <= scroll.width || scroll.scrollLeft <= 0) {
    throw new Error(`Wide prose table does not scroll inside the mobile reader: ${JSON.stringify(scroll)}`);
  }
  return { desktop, mobile: scroll };
}
