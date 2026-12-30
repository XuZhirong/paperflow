export interface Citation {
  index?: string;
  title?: string;
  authors?: string;
  authorsDisplay?: string;
  venue?: string;
  year?: string;
  arxivId?: string;
  doi?: string;
  pdfUrl?: string;
  externalUrl?: string;
  rawText: string;
}

const ARXIV_ID = String.raw`(?:\d{4}\.\d{4,5}|[a-z][\w.-]*\/\d{7})(?:v\d+)?`;
const ARXIV_BARE = new RegExp(`^${ARXIV_ID}$`, "i");
const ARXIV_TEXT = new RegExp(String.raw`\b(?:arXiv(?:\s+(?:preprint|e-prints))?[\s,:\u2013-]+(?:pages?\s+)?(?:arXiv[\s:\u2013-]+)?|CoRR[,\s]+abs\/)(${ARXIV_ID})\b`, "i");
const ARXIV_PATH = new RegExp(String.raw`^\/(?:abs|pdf|html)\/(${ARXIV_ID})(?:\.pdf)?\/?$`, "i");
const DOI = /\b10\.\d{4,9}\/[^\s<>"']+/i;
const DOI_HOST = /^(?:(?:dx|www)\.)?doi\.org\.?$/i;
const URL_TEXT = /https?:\/\/[^\s<>"']+/gi;
const EXTERNAL_LINKS = /\bExternal\s+Links\s*:/i;
const EMPTY_LINK_LABELS = /(?:^|[\s.,;])(?:(?:(?:URL|DOI)\s*:?|Note\s*:)[\s.,;]*)+$/i;
const MONTH = "jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?";
const MONTH_ONLY = new RegExp(String.raw`^(?:${MONTH})(?:\.?(?:\s+\d{1,2})?)?$`, "i");
const YEAR = /(?:^|[\s,;(])((?:18|19|20|21)\d{2}[a-z]?)(?=$|[\s,;.)])/gi;
const TITLE_DATE = new RegExp(String.raw`,\s*(?:(?:${MONTH})\.?\s+\d{1,2},?\s+)?((?:18|19|20|21)\d{2}[a-z]?)$`, "i");
const AUTHOR_YEAR = /^(.+?)\s*\(((?:18|19|20|21)\d{2}[a-z]?)\)\.?(?:\s+|$)/i;
const META_LEAD = /^(?:in(?:\s|:)|arxiv\b|(?:doi|https?|url|accessed)\s*:|proceedings\.?$|(?:journal|proceedings|transactions|conference|preprint|proc\.)\s)/i;
const METADATA_FIELD = /^(?:(?:in|doi|https?|url|accessed|arxiv)\s*:|proceedings\.?$)/i;
const PUBLISHER_SUFFIX = /,\s+[^,]+\b(?:press|publishing)\s*,\s*(?:18|19|20|21)\d{2}[a-z]?\.?$/i;
const ACCESS_DATE = /(?:^|\s)Accessed:\s*\d{4}-\d{2}-\d{2}\.?$/i;
const PROCEEDINGS_SUFFIX = /(?:^|\.\s+)Proceedings\.?$/i;
const ITALIC = "em, i, .ltx_font_italic";

const compact = (text: string) => text.replace(/\s+/g, " ").trim();
const trimDelimiters = (text: string) => text.replace(/^[\s,;]+|[\s.,;]+$/g, "");

export function safeHttpUrl(value: string): string | undefined {
  const text = value.trim();
  if (!/^https?:\/\/[^/]/i.test(text) || /[\s\\\u0000-\u001f\u007f]/.test(text)) return;
  try {
    const url = new URL(text);
    if (url.hostname && !url.username && !url.password) return url.href;
  } catch {
    return undefined;
  }
}

export function normalizeArxivId(value?: string | null): string | undefined {
  const id = value?.trim();
  return id && ARXIV_BARE.test(id) ? id.replace(/v\d+$/i, "").toLowerCase() : undefined;
}

export function normalizeDoi(value?: string | null): string | undefined {
  if (!value || value.length > 2048) return;
  const raw = value.trim().replace(/^doi\s*:\s*/i, "");
  const decode = (text: string) => decodeURIComponent(text.replace(/%(?![0-9a-f]{2})/gi, "%25"));
  try {
    const doi = decode(raw);
    let part = doi;
    for (;;) {
      if (/[\s\\\u0000-\u001f\u007f\ud800-\udfff]/u.test(part) || part.split("/").some((item) => item === "." || item === "..")) return;
      const decoded = decode(part);
      if (decoded === part) break;
      part = decoded;
    }
    const clean = trimLinkPunctuation(doi);
    return clean && clean.match(DOI)?.[0] === clean ? clean : undefined;
  } catch {
    return undefined;
  }
}

export function isPdfUrl(url: string): boolean {
  return /(?:\.pdf|\/pdf)\/?$/i.test(new URL(url).pathname);
}

function trimLinkPunctuation(value: string): string {
  let text = value.replace(/[.,;]+$/, "");
  for (const [open, close] of [["(", ")"], ["[", "]"]] as const) {
    while (text.endsWith(close) && text.split(close).length > text.split(open).length) {
      text = text.slice(0, -1);
    }
  }
  return text;
}

function splitAuthors(authors: string): string[] {
  const people: string[] = [];
  for (const part of authors.replace(/(?:,?\s+)?\bet al\.?$/i, "").split(/\s*(?:[;,](?:\s*(?:and|&)(?=\s))?|\s+(?:and|&)\s+)\s*/i)) {
    if (!part) continue;
    // Inverted names such as "Smith, J. R." use a comma within the name.
    if (people.length && /^(?:\p{Lu}\.?\s*){1,4}$/u.test(part)) {
      people[people.length - 1] += `, ${part}`;
    } else {
      people.push(part);
    }
  }
  return people;
}

function shortAuthors(authors: string): string {
  const people = splitAuthors(authors);
  if (people.length <= 1 || (people.length <= 4 && authors.length <= 108)) return authors;
  return `${people.slice(0, Math.min(3, people.length - 1)).join(", ")}, et al.`;
}

function looksLikeNames(text: string): boolean {
  const people = splitAuthors(text);
  return people.length > 0 && people.every((name) => {
    const words = name.split(/[ ,]+/);
    return words.length <= 6 && words.every((word) =>
      /^(?:de|del|da|van|von|der|la)$/.test(word) ||
      (/^[\p{Lu}\p{Lt}\p{Lo}\p{Nd}][\p{L}\p{M}\p{Nd}'’.-]*$/u.test(word) &&
        (!/^\p{Nd}/u.test(word) || /\p{Lu}/u.test(word))),
    );
  }) && /\p{L}/u.test(text);
}

function sentenceBreaks(text: string): number[] {
  return [...text.matchAll(/[.!?。]\s+/gu)]
    .filter((match) => !/(?<![\p{L}\p{N}])(?:\p{Lu}\.)+$/u.test(text.slice(0, match.index + 1)))
    .map((match) => match.index + match[0].length);
}

interface CitationParts {
  authors: string;
  title?: string;
  metadata: string;
  authorYear?: string;
  rawText?: string;
}

function splitFlatBody(text: string, italic: string[], repeatedLabel = false): CitationParts | undefined {
  const quoted = text.match(/^(.+?)[.,]?\s+["“]([^"”]+)["”][,.\s]*(.*)$/u);
  if (quoted && looksLikeNames(trimDelimiters(quoted[1]!))) {
    return { authors: quoted[1]!, title: quoted[2]!, metadata: quoted[3]! };
  }

  const date = text.match(AUTHOR_YEAR);
  const authorYear = date && looksLikeNames(trimDelimiters(date[1]!)) ? date : null;
  const authorEnd = authorYear?.[0].length ?? sentenceBreaks(text)[0];
  if (!authorEnd) return;
  const authors = trimDelimiters(authorYear?.[1] ?? text.slice(0, authorEnd));
  if (!looksLikeNames(authors)) return;

  const rest = text.slice(authorEnd);
  const quotedTitle = authorYear && rest.match(/^(?:“([^”]+)”|"([^"]+)")[,.\s]*(.*)$/u);
  if (quotedTitle) {
    return { authors, title: (quotedTitle[1] ?? quotedTitle[2])!, metadata: quotedTitle[3]!, authorYear: authorYear[2] };
  }

  if (repeatedLabel && rest.match(ARXIV_TEXT)?.index === 0) {
    return { authors, metadata: rest, authorYear: authorYear?.[2] };
  }
  const boundary = sentenceBreaks(rest)[0];
  if (!boundary) {
    const publisher = repeatedLabel ? rest.match(PUBLISHER_SUFFIX) : null;
    if (publisher?.index) {
      return { authors, title: rest.slice(0, publisher.index), metadata: rest.slice(publisher.index + 1).trim(), authorYear: authorYear?.[2] };
    }
    if (authorYear && rest && !META_LEAD.test(rest)) {
      return { authors, title: rest, metadata: "", authorYear: authorYear[2] };
    }
    return;
  }
  const title = rest.slice(0, boundary);
  const metadata = rest.slice(boundary);
  if (META_LEAD.test(metadata) || metadata.match(ARXIV_TEXT)?.index === 0 ||
    italic.some((part) => metadata.startsWith(part) || (repeatedLabel && trimDelimiters(title) === trimDelimiters(part))) ||
    /^(?:[^.!?]+[\s,;(])?\(?(?:18|19|20|21)\d{2}[a-z]?\)?\.?$/i.test(metadata)) {
    return { authors, title, metadata, authorYear: authorYear?.[2] };
  }
}

function splitFlatCitation(text: string, italic: string[]): CitationParts | undefined {
  const label = text.match(AUTHOR_YEAR);
  if (label && looksLikeNames(trimDelimiters(label[1]!))) {
    const body = text.slice(label[0].length);
    const parts = splitFlatBody(body, italic, true);
    if (parts) {
      const labelAuthor = splitAuthors(label[1]!)[0]?.toLowerCase();
      const surname = labelAuthor?.split(/\s+/).at(-1);
      const firstAuthor = splitAuthors(parts.authors)[0]?.toLowerCase();
      const title = trimDelimiters(parts.title ?? "");
      // An organization can be both the author and the title of a web reference.
      const hasTitle = /\p{L}/u.test(title) && !METADATA_FIELD.test(title) &&
        title.match(ARXIV_TEXT)?.index !== 0 && title.match(DOI)?.index !== 0;
      const expandedArxivAuthor = parts.title === undefined && firstAuthor !== labelAuthor;
      if (surname && firstAuthor?.split(/[\s,]+/).includes(surname) && (hasTitle || expandedArxivAuthor)) {
        return { ...parts, authorYear: parts.authorYear ?? label[2], rawText: body };
      }
    }
  }
  return splitFlatBody(text, italic);
}

function removeCitationExtras(entry: HTMLElement, urls: string[]) {
  entry.querySelectorAll(".ltx_bib_cited").forEach((node) => node.remove());
  const walker = entry.ownerDocument.createTreeWalker(entry, NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode() as Text | null; node; node = walker.nextNode() as Text | null) {
    const label = node.data.match(EXTERNAL_LINKS);
    if (!label || node.parentElement?.closest(".ltx_bib_title")) continue;
    const block = node.parentElement?.closest(".ltx_bibblock, p") ?? entry;
    const range = entry.ownerDocument.createRange();
    range.setStart(node, label.index!);
    range.setEnd(block, block.childNodes.length);
    const tail = compact(range.toString().replace(EXTERNAL_LINKS, ""));
    if (tail && !/^(?:https?:\/\/|links?\b)/i.test(tail) &&
      !range.cloneContents().querySelector("a[href], .ltx_bib_links")) continue;
    urls.push(...(tail.match(URL_TEXT) ?? []));
    range.deleteContents();
    break;
  }
}

export function parseCitation(element: HTMLElement, anchorText = ""): Citation {
  const entry = element.cloneNode(true) as HTMLElement;
  entry.querySelectorAll("br").forEach((br) => br.replaceWith(" "));
  entry.querySelectorAll("p").forEach((paragraph) => paragraph.after(" "));
  const tag = entry.querySelector(".ltx_tag_bibitem");
  const tagText = compact(tag?.textContent ?? "");
  const tagYear = tagText.match(AUTHOR_YEAR)?.[2];
  const original = compact(entry.textContent ?? "");
  const index = tagText.match(/^\[?(\d+[a-z]?)\]?$/i)?.[1] ??
    original.match(/^\[(\d+[a-z]?)\]/i)?.[1] ?? anchorText.trim().match(/^\[?(\d+[a-z]?)\]?$/i)?.[1];
  tag?.remove();
  const urls = Array.from(entry.querySelectorAll("a[href]"), (link) => link.getAttribute("href") ?? "");
  removeCitationExtras(entry, urls);
  entry.querySelectorAll(".ltx_bibblock").forEach((block) => block.after(" "));
  const text = compact(entry.textContent ?? "").replace(/^\[\d+[a-z]?\]\s*/i, "");
  const blocks = Array.from(entry.querySelectorAll(".ltx_bibblock"), (node) => ({
    text: compact(node.textContent ?? ""),
    italic: !!node.querySelector(ITALIC),
  })).filter((block) => block.text);
  const italic = Array.from(entry.querySelectorAll(ITALIC))
    .map((part) => compact(part.textContent ?? "")).filter(Boolean);

  // Prefer author/title/venue blocks, but don't discard substantive text outside them.
  const [authorBlock, titleBlock, ...rest] = blocks;
  const secondIsMetadata = titleBlock && (
    /^(?:arxiv\s+(?:preprint|e-prints)\b|arxiv\s*:|(?:doi|https?)\s*:|\(?\d{4}[a-z]?\)?[.,]?$)/i.test(titleBlock.text) ||
    titleBlock.text.match(ARXIV_TEXT)?.index === 0 ||
    (META_LEAD.test(titleBlock.text) && (titleBlock.italic || !rest.length))
  );
  const date = authorBlock?.text.match(AUTHOR_YEAR);
  const authorYear = date?.[0] === authorBlock?.text ? date : undefined;
  const parts: CitationParts | undefined = authorBlock && titleBlock && !secondIsMetadata &&
    text.replace(/\s/g, "") === blocks.map((block) => block.text).join("").replace(/\s/g, "")
    ? {
      authors: authorYear?.[1] ?? authorBlock.text,
      title: titleBlock.text,
      metadata: rest.map((block) => block.text).join(" "),
      authorYear: authorYear?.[2],
    }
    : splitFlatCitation(text, italic);
  const metadata = parts?.metadata ?? text;
  urls.push(...(metadata.match(URL_TEXT) ?? []));

  let arxivId = metadata.match(ARXIV_TEXT)?.[1];
  let doi = normalizeDoi(metadata.replace(URL_TEXT, "").match(DOI)?.[0]);
  let pdfUrl: string | undefined;
  let externalUrl: string | undefined;
  for (const url of urls) {
    const href = safeHttpUrl(trimLinkPunctuation(url.trim()));
    if (!href) continue;
    const { hostname, pathname } = new URL(href);
    const fromArxiv = /^(?:www\.)?arxiv\.org$/i.test(hostname) ? pathname.match(ARXIV_PATH)?.[1] : undefined;
    arxivId ??= fromArxiv;
    if (DOI_HOST.test(hostname)) {
      // URL normalizes dot segments; validate the original DOI path first.
      doi ??= normalizeDoi(url.trim().match(/^https?:\/\/[^/?#]+\/([^?#]*)/i)?.[1]);
      continue;
    }
    if (fromArxiv) continue;
    if (isPdfUrl(href)) pdfUrl ??= href;
    else externalUrl ??= href;
  }

  let venue = metadata.replace(ACCESS_DATE, "").trimEnd().replace(PROCEEDINGS_SUFFIX, ".")
    .replace(URL_TEXT, "")
    .replace(ARXIV_TEXT, "").replace(DOI, "").replace(/\bdoi\s*:\s*/gi, "")
    .replace(EMPTY_LINK_LABELS, "");
  if (arxivId) venue = venue.replace(/\barXiv\s+(?:preprint|e-prints)\b/gi, "");
  const yearMatch = [...venue.matchAll(YEAR)].filter((match) => {
    const tail = venue.slice(match.index + match[0].length);
    return /^[\s.,;)]*$/.test(tail) || (match[0].startsWith("(") && tail.startsWith(")")) ||
      (!parts && /^\.\s/.test(tail));
  }).at(-1);
  const metadataYear = yearMatch?.[1];
  if (yearMatch && metadataYear) {
    const start = yearMatch.index + yearMatch[0].lastIndexOf(metadataYear);
    const before = venue.slice(0, start);
    const after = venue.slice(start + metadataYear.length);
    venue = before.endsWith("(") && after.startsWith(")") ? before.slice(0, -1) + after.slice(1) : before + after;
  }
  venue = trimDelimiters(compact(venue).replace(EMPTY_LINK_LABELS, "")).replace(/^in(?:\s*:\s*|\s+|$)/i, "");
  if (arxivId && /^arxiv$/i.test(venue)) venue = "";
  if (MONTH_ONLY.test(venue)) venue = "";

  let title = parts?.title && trimDelimiters(parts.title);
  const titleDate = metadataYear ? undefined : title?.match(TITLE_DATE);
  const year = metadataYear ?? titleDate?.[1] ?? parts?.authorYear ?? tagYear;
  if (title && titleDate) title = trimDelimiters(title.slice(0, titleDate.index));
  const authors = parts && trimDelimiters(parts.authors).replace(/\bet al$/i, "et al.");
  return {
    index: index && `[${index}]`,
    title: title || undefined,
    authors: authors || undefined,
    authorsDisplay: authors ? shortAuthors(authors) : undefined,
    venue: title && venue ? venue : undefined,
    year,
    arxivId,
    doi,
    pdfUrl,
    externalUrl,
    rawText: parts?.rawText ?? text,
  };
}
