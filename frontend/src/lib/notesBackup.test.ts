import { expect, it } from "vitest";
import { isCanonicalKey, parseNotesBackup } from "./notesBackup";

it("accepts modern arXiv IDs and either case of legacy arXiv subject class", () => {
  for (const key of ["arxiv:2601.12345", "arxiv:math/0601001", "arxiv:math.AG/0601001", "arxiv:math.ag/0601001", "arxiv:math.Ag/0601001"]) {
    expect(isCanonicalKey(key), key).toBe(true);
  }
  expect(isCanonicalKey("arxiv:math.ag/0601001v1")).toBe(false);
  expect(isCanonicalKey("arxiv:MATH.ag/0601001")).toBe(false);
});

it("requires canonical lowercase DOIs and matches backend character and length checks", () => {
  expect(isCanonicalKey("doi:10.1000/édition.(v2)")).toBe(true);
  expect(isCanonicalKey("doi:10.1000/" + "é".repeat(2036))).toBe(true);
  expect(isCanonicalKey("doi:10.1000/" + "😀".repeat(2036))).toBe(true);
  for (const value of [
    "doi:10.1000/Citation", "DOI:10.1000/citation",
    "doi:10.1000/cite me", "doi:10.1000/unsafe<id>", "doi:10.1000/value\\suffix",
    "doi:10.1000/control\u0085", "doi:10.1000/" + "é".repeat(2037), "doi:10.100/a", null,
  ]) expect(isCanonicalKey(value), String(value).slice(0, 40)).toBe(false);
});

it("keeps stored canonical IDs stable during backup import", () => {
  const arxiv = "arxiv:math.ag/0601001";
  const doi = "doi:10.1000/paper";
  const parsed = parseNotesBackup(JSON.stringify({ paper_states: [{ canonical_key: doi }, { canonical_key: arxiv }] }));
  expect(parsed.paper_states.map((paper) => paper.canonical_key)).toEqual([doi, arxiv]);
  expect(() => parseNotesBackup(JSON.stringify({ paper_states: [{ canonical_key: "doi:10.1000/Paper" }] }))).toThrow();
});
