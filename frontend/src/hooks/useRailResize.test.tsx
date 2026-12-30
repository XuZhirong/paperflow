// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";
import { useRailResize } from "./useRailResize";

function Resizer() {
  const { rightWidth, maxRightWidth, startRailResize, resetRailWidth } = useRailResize(false);
  return <div role="separator" tabIndex={0} aria-valuenow={rightWidth} aria-valuemax={maxRightWidth}
    onPointerDown={startRailResize} onDoubleClick={resetRailWidth} />;
}

it("drags to 60% and restores the saved width above 560px after a reload and viewport changes", () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("innerWidth", 1600);
  localStorage.setItem("pf_right_w", "760");
  const host = document.body.appendChild(document.createElement("div"));
  const root = createRoot(host);
  const html = document.documentElement;
  const cssWidth = () => html.style.getPropertyValue("--pf-right-w");
  const pointer = (type: string, target: EventTarget, clientX: number, pointerId = 1) => {
    const event = new MouseEvent(type, { clientX, bubbles: true, cancelable: true, button: 0 });
    Object.defineProperty(event, "pointerId", { value: pointerId });
    act(() => target.dispatchEvent(event));
  };
  const resizeViewport = (width: number) => {
    vi.stubGlobal("innerWidth", width);
    act(() => window.dispatchEvent(new Event("resize")));
  };

  try {
    act(() => root.render(<Resizer key="first" />));
    const grip = host.firstElementChild!;
    expect(grip.getAttribute("aria-valuemax")).toBe("960");
    expect(cssWidth()).toBe("760px");
    pointer("pointerdown", grip, 830);
    expect(html.dataset.railResizing).toBe("true");
    pointer("pointermove", window, 750, 2);
    expect(cssWidth()).toBe("760px");
    pointer("pointermove", window, 750);
    expect(cssWidth()).toBe("840px");
    expect(grip.getAttribute("aria-valuenow")).toBe("840");
    pointer("pointermove", window, 450);
    expect(cssWidth()).toBe("960px");
    pointer("pointerup", window, 450);
    expect(html.dataset.railResizing).toBeUndefined();
    expect(localStorage.getItem("pf_right_w")).toBe("960");

    act(() => root.render(<Resizer key="reload" />));
    expect(cssWidth()).toBe("960px");
    resizeViewport(1000);
    expect(host.firstElementChild?.getAttribute("aria-valuemax")).toBe("537");
    expect(cssWidth()).toBe("537px");
    expect(localStorage.getItem("pf_right_w")).toBe("960");
    resizeViewport(1600);
    expect(cssWidth()).toBe("960px");
    pointer("pointerdown", host.firstElementChild!, 630);
    pointer("pointermove", window, 1500);
    expect(cssWidth()).toBe("320px");
    pointer("pointerup", window, 1500);
    act(() => host.firstElementChild?.dispatchEvent(new MouseEvent("dblclick", { bubbles: true })));
    expect(cssWidth()).toBe("384px");
    expect(localStorage.getItem("pf_right_w")).toBe("384");
  } finally {
    act(() => root.unmount());
    host.remove();
    localStorage.removeItem("pf_right_w");
    html.style.removeProperty("--pf-right-w");
    vi.unstubAllGlobals();
  }
});
