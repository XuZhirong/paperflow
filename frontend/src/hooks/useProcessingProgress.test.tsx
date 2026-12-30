// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";
import * as progress from "../lib/progressEta";
import type { JobState, PaperSummary } from "../types/api";
import { useProcessingProgress } from "./useProcessingProgress";

it("samples immediately when reduced motion changes and removes the listener on unmount", () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  const query = Object.assign(new EventTarget(), { matches: false });
  const remove = vi.spyOn(query, "removeEventListener");
  vi.stubGlobal("matchMedia", () => query);
  const sample = vi.spyOn(progress, "sampleProgressPct").mockImplementation((_key, _target, _now, reduced) => reduced ? 59 : 18);
  const host = document.createElement("div");
  const root = createRoot(host);
  const papers = [{ id: "processing-paper", pipeline_state: "translating", total_blocks: 100, translated_blocks: 60 }] as PaperSummary[];

  function Probe() {
    const { library } = useProcessingProgress(null, null, papers);
    return <output>{library["processing-paper"]}</output>;
  }

  try {
    act(() => root.render(<Probe />));
    expect(host.textContent).toBe("18");
    query.matches = true;
    act(() => query.dispatchEvent(new Event("change")));
    expect(host.textContent).toBe("59");
    expect(sample).toHaveBeenLastCalledWith(expect.any(String), expect.any(Number), expect.any(Number), true);
  } finally {
    act(() => root.unmount());
    expect(remove).toHaveBeenCalledWith("change", expect.any(Function));
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  }
});

it("keeps active progress on completed and partial summaries and shares the supplemental job percentage", () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("matchMedia", () => Object.assign(new EventTarget(), { matches: true }));
  const host = document.createElement("div");
  const root = createRoot(host);
  const complete = { id: "complete-active", pipeline_state: "completed", job_progress: 0.45, available_modes: ["html"] } as PaperSummary;
  const partial = { ...complete, id: "partial-active", pipeline_state: "partial", job_progress: 0.6 } satisfies PaperSummary;
  const job: JobState = {
    id: "pdf", paper_id: complete.id, job_type: "fallback_babeldoc", status: "running", stage: "babeldoc", stage_label: "",
    progress: 0.67, total_steps: 0, completed_steps: 0, failed_steps: 0, error_message: null, payload: {},
    created_at: "2026-01-01", updated_at: "2026-01-01", started_at: null, finished_at: null,
  };

  function Probe({ rows, selected = null, active = null }: {
    rows: PaperSummary[]; selected?: PaperSummary | null; active?: JobState | null;
  }) {
    const { library, current } = useProcessingProgress(selected, active, rows);
    return <output>{JSON.stringify([library, current?.scope, current?.pct])}</output>;
  }

  try {
    const rows = [complete, partial];
    act(() => root.render(<Probe rows={rows} />));
    expect(JSON.parse(host.textContent!)).toEqual([{ [complete.id]: 45, [partial.id]: 60 }, null, null]);
    act(() => root.render(<Probe rows={rows} selected={complete} active={job} />));
    expect(JSON.parse(host.textContent!)).toEqual([{ [complete.id]: 67, [partial.id]: 60 }, "supplemental-pdf", 67]);
    act(() => root.render(<Probe rows={rows.map((paper) => ({ ...paper, job_progress: null }))} />));
    expect(JSON.parse(host.textContent!)).toEqual([{}, null, null]);
  } finally {
    act(() => root.unmount());
    vi.unstubAllGlobals();
  }
});
