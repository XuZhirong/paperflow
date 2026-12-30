// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";
import { api } from "../lib/api";
import type { PaperDetail } from "../types/api";
import { usePaperSync } from "./usePaperSync";

it("uses the latest reading position callback on refresh without reconnecting SSE", async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  const connect = vi.fn();
  const close = vi.fn();
  vi.stubGlobal("EventSource", class {
    constructor(url: string) { connect(url); }
    addEventListener() {}
    removeEventListener() {}
    close = close;
  });
  const getPaperState = vi.spyOn(api, "getPaperState").mockResolvedValue({
    paper: { id: "paper", reading_progress: 0 } as PaperDetail,
    active_job: null, blocks: [], annotations: [], server_time: "",
  });

  type Capture = () => (paper: PaperDetail) => PaperDetail;
  function Reader({ capture }: { capture: Capture }) {
    const { paper, refreshState } = usePaperSync({ paperId: "paper", captureReadingPosition: capture });
    return <button onClick={() => void refreshState()}>{paper?.reading_progress}</button>;
  }

  const host = document.body.appendChild(document.createElement("div"));
  const root = createRoot(host);
  const render = (progress: number) => act(async () => {
    root.render(<Reader capture={() => (paper) => ({ ...paper, reading_progress: progress })} />);
  });

  try {
    await render(0.1);
    expect(host.textContent).toBe("0.1");
    await render(0.2);
    expect(connect).toHaveBeenCalledExactlyOnceWith(api.eventsUrl("paper"));
    expect(close).not.toHaveBeenCalled();
    expect(getPaperState).toHaveBeenCalledTimes(1);
    expect(host.textContent).toBe("0.1");
    await act(async () => host.querySelector("button")!.click());
    expect(host.textContent).toBe("0.2");
  } finally {
    await act(async () => root.unmount());
    host.remove();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  }
});
