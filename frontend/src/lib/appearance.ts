export function observeAppearance(onChange: () => void): () => void {
  const observer = new MutationObserver(onChange);
  observer.observe(document.documentElement, {
    attributeFilter: ["data-theme", "data-palette", "data-adaptive-hue"],
  });
  return () => observer.disconnect();
}
