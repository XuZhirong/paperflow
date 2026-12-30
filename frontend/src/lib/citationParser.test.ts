// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import { parseCitation } from "./citationParser";

function parseEntry(html: string) {
  const entry = document.createElement("div");
  entry.innerHTML = html;
  return parseCitation(entry);
}

describe("parseCitation", () => {
  it.each([
    ["Mem0", "2026", "Mem0 Open Source v2 to v3 Migration Guide", "https://docs.mem0.ai/migration/oss-v2-to-v3"],
    ["Qwen2.5 Team", "2024", "Qwen2.5 Technical Report", "https://example.org/qwen"],
    ["GPT-4 Team", "2023", "GPT-4 Technical Report", "https://example.org/gpt"],
    ["Yi-1.5", "2024", "Yi-1.5 Technical Report", "https://example.org/yi"],
    ["Mem-eval-suite Team", "2026", "LoCoMo-Refined: Recalibrating LoCoMo for Long-Conversation Memory Evaluation", "https://github.com/mem-eval-suite/LoCoMo_refined"],
    ["OpenBear AI", "2026", "OpenBear AI", "https://openbear.com/"],
  ])("extracts a structured author–year entry for %s", (authors, year, title, url) => {
    const citation = parseEntry(`${authors} (${year}). ${title}. ${url}. Accessed: 2026-12-03.`);
    expect(citation).toMatchObject({ authors, authorsDisplay: authors, title, year, externalUrl: url });
    expect(citation.venue).toBeUndefined();
  });

  it("extracts the title of an author–year entry with no venue or URL", () => {
    expect(parseEntry("Qwen2.5 Team (2024). Qwen2.5 Technical Report.")).toMatchObject({
      authors: "Qwen2.5 Team", title: "Qwen2.5 Technical Report", year: "2024",
    });
  });

  it("handles inverted initials, short author display, and labeled arXiv URLs", () => {
    const citation = parseEntry(
      "Chhikara, P., D. Khant, S. Aryan, T. Singh, and D. Yadav (2025). " +
      "Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory. " +
      'arXiv: 2504.19413. URL: <a href="https://arxiv.org/abs/2504.19413">https://arxiv.org/abs/2504.19413</a>.',
    );
    expect(citation).toMatchObject({
      authors: "Chhikara, P., D. Khant, S. Aryan, T. Singh, and D. Yadav",
      authorsDisplay: "Chhikara, P., D. Khant, S. Aryan, et al.",
      title: "Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory",
      year: "2025",
      arxivId: "2504.19413",
    });
    expect(citation.venue).toBeUndefined();
  });

  it("keeps the conference name and DOI while removing a trailing Proceedings marker", () => {
    const venue = "Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics " +
      "(Volume 1: Long Papers), pp. 13851–13870";
    expect(parseEntry(
      "Maharana, A., D.-H. Lee, S. Tulyakov, M. Bansal, F. Barbieri, and Y. Fang (2024). " +
      `“Evaluating Very Long-Term Conversational Memory of LLM Agents”. In: ${venue}. ` +
      "DOI: 10.18653/v1/2024.acl-long.747. Proceedings.",
    )).toMatchObject({
      title: "Evaluating Very Long-Term Conversational Memory of LLM Agents",
      authorsDisplay: "Maharana, A., D.-H. Lee, S. Tulyakov, et al.",
      year: "2024",
      doi: "10.18653/v1/2024.acl-long.747",
      venue,
    });
  });

  it("keeps a multi-sentence quoted title and venue volume before an arXiv suffix", () => {
    expect(parseEntry(
      'Rafailov, R., A. Sharma, and E. Mitchell (2023). "Direct Preference Optimization: Why? A Reward Model". ' +
      "In: Advances in Neural Information Processing Systems. Vol. 36. arXiv: 2305.18290. Proceedings.",
    )).toMatchObject({
      title: "Direct Preference Optimization: Why? A Reward Model",
      year: "2023",
      venue: "Advances in Neural Information Processing Systems. Vol. 36",
      arxivId: "2305.18290",
    });
  });

  it("handles unquoted author–year entries followed by In: and preserves named proceedings", () => {
    expect(parseEntry("Jane Smith (2024). A Study of Archives. In: Proceedings of the Archive Conference.")).toMatchObject({
      title: "A Study of Archives", year: "2024", venue: "Proceedings of the Archive Conference",
    });
  });

  it("parses arXiv HTML bibliography blocks with a numeric tag and linked text", () => {
    expect(parseEntry(`
      <span class="ltx_tag_bibitem">[4]</span><span class="ltx_bibblock">J. Smith and M. Doe.</span>
      <span class="ltx_bibblock">A study of archives.</span>
      <span class="ltx_bibblock"><em>Archive Journal</em>, 2024.</span>
      <span class="ltx_bibblock"><a href="https://doi.org/10.1234/archive">DOI</a></span>
    `)).toMatchObject({
      index: "[4]", authors: "J. Smith and M. Doe", title: "A study of archives",
      year: "2024", doi: "10.1234/archive",
    });
  });

  it("recognizes an author–year label repeated before the author list", () => {
    expect(parseEntry("Smith et al. (2021) Jane Smith and John Doe. An Archive. arXiv: 2101.12345.")).toMatchObject({
      authors: "Jane Smith and John Doe", title: "An Archive", year: "2021", arxivId: "2101.12345",
    });
  });

  it.each([
    "Smith (2021) Jane Smith. Deep Learning, MIT Press, 2021.",
    "Smith (2021) Jane Smith. <em>Deep Learning</em>. MIT Press.",
  ])("uses the full author and book title after a repeated label in %s", (entry) => {
    expect(parseEntry(entry)).toMatchObject({
      authors: "Jane Smith", authorsDisplay: "Jane Smith", title: "Deep Learning", venue: "MIT Press", year: "2021",
    });
  });

  it("keeps the full author and arXiv ID when a repeated-label entry omits the title", () => {
    expect(parseEntry("Smith et al. (2021) Jane Smith. arXiv: 2101.12345.")).toMatchObject({
      authors: "Jane Smith", title: undefined, year: "2021", arxivId: "2101.12345",
    });
  });

  it("keeps an organization's self-titled entry with a URL", () => {
    expect(parseEntry("OpenBear AI (2026). OpenBear AI. https://openbear.com/")).toMatchObject({
      authors: "OpenBear AI", title: "OpenBear AI", year: "2026", externalUrl: "https://openbear.com/",
    });
  });

  it.each(["3Blue1Brown", "01.AI"])("accepts the digit-initial organization %s", (authors) => {
    expect(parseEntry(`${authors} (2024). The Technical Report. https://example.org/report.`)).toMatchObject({
      authors, title: "The Technical Report", year: "2024", externalUrl: "https://example.org/report",
    });
  });
});
