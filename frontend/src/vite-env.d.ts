/// <reference types="vite/client" />

// CSS Custom Highlight API types (supported in modern Chromium & Safari)
declare global {
  interface Highlight extends Set<AbstractRange> {
    priority: number;
    type: "highlight" | "spelling-error" | "grammar-error";
  }

  var Highlight: {
    prototype: Highlight;
    new (...initialRanges: AbstractRange[]): Highlight;
  };

  interface HighlightRegistry extends Map<string, Highlight> {}

  namespace CSS {
    const highlights: HighlightRegistry | undefined;
  }
}

export {};
