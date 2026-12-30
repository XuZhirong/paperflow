import { isPublicMode } from "../lib/runtime";
import { ArrowUpRight, BookOpen, Plus } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api } from "../lib/api";
import { isPdfUrl, normalizeArxivId, normalizeDoi, safeHttpUrl, type Citation } from "../lib/citationParser";
import type { PaperSummary, ReferenceResolveResponse } from "../types/api";

interface CitationPreviewProps {
  citation: Citation;
  fallbackHtml: string;
  papers: PaperSummary[];
  onOpenPaperInsight: (paperId: string) => void;
  onIngestReference: (ingestInput: string, label?: string) => Promise<{ paperId: string | null; existed: boolean }>;
}

type ReferenceLinks = Omit<ReferenceResolveResponse, "existing_paper_id" | "existing_paper_title">;
const resolutionCache = new Map<string, ReferenceLinks>();
const MAX_CACHED_REFERENCES = 128;

export function citationKey({ rawText, arxivId, doi, externalUrl, pdfUrl }: Citation): string {
  return JSON.stringify([rawText, arxivId, doi, externalUrl, pdfUrl]);
}

function normalizeTitle(title?: string | null): string {
  return title?.normalize("NFKC").toLowerCase().replace(/[^\p{L}\p{N}]/gu, "") ?? "";
}

function matchLibraryPaper(papers: PaperSummary[], citation: Citation, resolution: ReferenceLinks | null) {
  const arxivIds = [citation.arxivId, resolution?.arxiv_id].flatMap((id) => normalizeArxivId(id) ?? []);
  const dois = [citation.doi, resolution?.doi].flatMap((doi) => normalizeDoi(doi)?.toLowerCase() ?? []);
  const byId = (arxivIds.length ? papers.find((paper) => arxivIds.includes(normalizeArxivId(paper.arxiv_id) ?? "")) : undefined) ??
    (dois.length ? papers.find((paper) => dois.includes(normalizeDoi(paper.doi)?.toLowerCase() ?? "")) : undefined);
  if (byId) return byId;
  const title = normalizeTitle(citation.title);
  if (!title) return;
  const byTitle = papers.filter((paper) => normalizeTitle(paper.title) === title || normalizeTitle(paper.title_zh) === title);
  return byTitle.length === 1 ? byTitle[0] : undefined;
}

function referenceSources(citation: Citation, resolution: ReferenceLinks | null) {
  const arxivId = normalizeArxivId(citation.arxivId) ?? normalizeArxivId(resolution?.arxiv_id);
  const doi = normalizeDoi(resolution?.doi ?? citation.doi);
  const preferredUrl = safeHttpUrl(resolution?.preferred_url ?? "");
  const preferredLabel = resolution?.preferred_label ?? "";
  const arxivUrl = safeHttpUrl(resolution?.arxiv_url ?? "") ??
    (/\barxiv\b/i.test(preferredLabel) ? preferredUrl : undefined) ??
    (arxivId ? `https://arxiv.org/abs/${arxivId}` : undefined);
  const pdfUrl = safeHttpUrl(resolution?.pdf_url ?? "") ?? citation.pdfUrl ??
    (preferredUrl && (isPdfUrl(preferredUrl) || /\bpdf\b/i.test(preferredLabel)) ? preferredUrl : undefined);
  const doiUrl = doi && `https://doi.org/${doi.split("/").map(encodeURIComponent).join("/")}`;
  const landingUrl = preferredUrl ?? doiUrl ?? safeHttpUrl(resolution?.landing_url ?? "") ?? citation.externalUrl;
  const isDoiLink = landingUrl && (
    (landingUrl === preferredUrl && /\bdoi\b/i.test(preferredLabel)) ||
    /^(?:dx\.)?doi\.org$/i.test(new URL(landingUrl).hostname)
  );
  const link = arxivUrl ? { href: arxivUrl, label: arxivId ? `arXiv:${arxivId}` : "arXiv" }
    : pdfUrl ? { href: pdfUrl, label: "PDF 原文" }
    : landingUrl ? { href: landingUrl, label: isDoiLink ? "DOI" : "原文页" }
    : null;
  return {
    arxivId,
    link,
    ingestInput: resolution?.ingest_input?.trim() || arxivId || doi || pdfUrl,
  };
}

export function CitationPreview({
  citation, fallbackHtml, papers, onOpenPaperInsight, onIngestReference,
}: CitationPreviewProps) {
  const { title, authors, authorsDisplay, venue, year, arxivId, doi, pdfUrl, externalUrl, rawText } = citation;
  const lookupKey = citationKey(citation);
  const [resolution, setResolution] = useState(() => resolutionCache.get(lookupKey) ?? null);
  const [resolvedPaperId, setResolvedPaperId] = useState<string | null>(null);
  const [lookupFailed, setLookupFailed] = useState(false);
  const [ingestedPaperId, setIngestedPaperId] = useState<string | null>(null);
  const [ingesting, setIngesting] = useState(false);
  const ingestBusy = useRef(false);

  const sources = referenceSources(citation, resolution);
  const matched = papers.find((paper) => paper.id === ingestedPaperId) ??
    matchLibraryPaper(papers, citation, resolution) ??
    papers.find((paper) => paper.id === resolvedPaperId);
  const existingPaperId = matched?.id;
  const lookingUp = !isPublicMode() && !existingPaperId && !resolution && !lookupFailed && Boolean(rawText || doi || pdfUrl || externalUrl) &&
    (!sources.arxivId || !sources.link || !sources.ingestInput);

  useEffect(() => {
    if (!lookingUp) return;
    const controller = new AbortController();
    // Skip lookups cancelled during the same render, including Strict Mode's effect replay.
    queueMicrotask(() => {
      if (controller.signal.aborted) return;
      void api.resolveReference({
        title, authors, year, venue, arxiv_id: arxivId, doi, url: pdfUrl ?? externalUrl, raw_text: rawText,
      }, controller.signal).then((result) => {
        if (controller.signal.aborted) return;
        const { existing_paper_id, existing_paper_title: _existingTitle, ...links } = result;
        if (links.source !== "library" && links.source !== "none") {
          if (resolutionCache.size >= MAX_CACHED_REFERENCES) {
            const oldest = resolutionCache.keys().next();
            if (!oldest.done) resolutionCache.delete(oldest.value);
          }
          resolutionCache.set(lookupKey, links);
        }
        setResolution(links);
        setResolvedPaperId(existing_paper_id);
      }).catch(() => {
        if (!controller.signal.aborted) setLookupFailed(true);
      });
    });
    return () => controller.abort();
  }, [lookingUp, lookupKey, title, authors, year, venue, arxivId, doi, pdfUrl, externalUrl, rawText]);

  const handlePaperFlowClick = async () => {
    if (ingestBusy.current || lookingUp) return;
    if (existingPaperId) {
      onOpenPaperInsight(existingPaperId);
      return;
    }
    if (!sources.ingestInput) return;
    ingestBusy.current = true;
    setIngesting(true);
    try {
      const { paperId } = await onIngestReference(sources.ingestInput, title);
      if (paperId) setIngestedPaperId(paperId);
    } finally {
      ingestBusy.current = false;
      setIngesting(false);
    }
  };
  const canUsePaperFlow = !lookingUp && Boolean(existingPaperId || (!isPublicMode() && sources.ingestInput));

  return (
    <div className="pf-ref-popover-body">
      {title ? (
        <>
          <p className="pf-cite-title">{title}</p>
          {authorsDisplay && (
            <p className="pf-cite-authors" title={authors !== authorsDisplay ? authors : undefined}>{authorsDisplay}</p>
          )}
          {venue && <cite className="pf-cite-venue">{venue}</cite>}
        </>
      ) : <div className="pf-cite-fallback" dangerouslySetInnerHTML={{ __html: fallbackHtml }} />}
      {(year || sources.link || lookingUp || canUsePaperFlow) && (
        <div className="pf-cite-meta">
          {year && <span className="pf-cite-chip">{year}</span>}
          {sources.link && (
            <a className="pf-cite-chip" href={sources.link.href} title={sources.link.href}
              target="_blank" rel="noopener noreferrer">
              {sources.link.label}<ArrowUpRight size={11} aria-hidden="true" />
            </a>
          )}
          <span className="pf-cite-lookup" role="status">{lookingUp ? "查找原文…" : ""}</span>
          {canUsePaperFlow && (
            <button type="button" className="pf-cite-chip pf-cite-paperflow"
              disabled={ingesting} aria-busy={ingesting || undefined}
              title={matched?.title || title}
              onClick={() => void handlePaperFlowClick()}>
              {ingesting ? "导入中…" : existingPaperId ? (
                <><BookOpen size={12} aria-hidden="true" />打开解读<ArrowUpRight size={11} aria-hidden="true" /></>
              ) : <><Plus size={12} aria-hidden="true" />导入 PaperFlow</>}
            </button>
          )}
        </div>
      )}
    </div>
  );
}
