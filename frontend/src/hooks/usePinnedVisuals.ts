import { useCallback, useMemo, useRef, useState } from "react";
import type { PinnedVisual } from "../types/ui";

export function usePinnedVisuals(
  paperId: string | null,
  onToast: (kind: "info" | "success" | "error", text: string) => void,
) {
  const [pinnedVisuals, setPinnedVisuals] = useState<PinnedVisual[]>([]);
  const [pinnedDockExpanded, setPinnedDockExpanded] = useState(false);
  const [activePinnedId, setActivePinnedId] = useState<string | null>(null);
  const [pinnedLightboxOpen, setPinnedLightboxOpen] = useState(false);

  const pinnedVisualsRef = useRef(pinnedVisuals);
  pinnedVisualsRef.current = pinnedVisuals;

  const togglePinVisual = useCallback(
    (item: PinnedVisual) => {
      const curr = pinnedVisualsRef.current;
      const matches = (v: PinnedVisual) =>
        v.paperId === item.paperId && v.pinKey === item.pinKey;

      const existing = curr.find(matches);
      if (existing) {
        const next = curr.filter((v) => !matches(v));
        pinnedVisualsRef.current = next;
        setPinnedVisuals(next);
        const remainingForPaper = next.filter((v) => v.paperId === item.paperId);
        setActivePinnedId((currActive) =>
          currActive === existing.id ? (remainingForPaper[0]?.id ?? null) : currActive,
        );
        onToast("info", "已取消钉住");
        return;
      }

      const deduped = curr.filter((v) => !matches(v));
      const next = [item, ...deduped];
      pinnedVisualsRef.current = next;
      setPinnedVisuals(next);
      setActivePinnedId(item.id);
      setPinnedDockExpanded(true);
      onToast("success", `已钉住：${item.label}`);
    },
    [onToast],
  );

  const unpinVisual = useCallback((id: string) => {
    const curr = pinnedVisualsRef.current;
    const removed = curr.find((item) => item.id === id);
    const next = curr.filter((item) => item.id !== id);
    pinnedVisualsRef.current = next;
    setPinnedVisuals(next);
    const remainingForPaper = removed
      ? next.filter((item) => item.paperId === removed.paperId)
      : next;
    setActivePinnedId((currActive) =>
      currActive === id ? (remainingForPaper[0]?.id ?? null) : currActive,
    );
  }, []);

  const clearPaperVisuals = useCallback((paperId: string) => {
    const current = pinnedVisualsRef.current;
    const removed = new Set(current.filter((item) => item.paperId === paperId).map((item) => item.id));
    if (!removed.size) return;
    const next = current.filter((item) => item.paperId !== paperId);
    pinnedVisualsRef.current = next;
    setPinnedVisuals(next);
    setActivePinnedId((id) => id && removed.has(id) ? null : id);
  }, []);

  const currentPaperPinned = useMemo(
    () => (paperId ? pinnedVisuals.filter((v) => v.paperId === paperId) : []),
    [pinnedVisuals, paperId],
  );

  const pinnedKeys = useMemo(() => {
    const set = new Set<string>();
    for (const v of currentPaperPinned) {
      set.add(v.pinKey);
    }
    return set;
  }, [currentPaperPinned]);

  const pinnedBlockIds = useMemo(() => {
    const set = new Set<string>();
    for (const v of currentPaperPinned) {
      if (v.blockId && v.pinKey === `block:${v.blockId}`) {
        set.add(v.blockId);
      }
    }
    return set;
  }, [currentPaperPinned]);

  return {
    currentPaperPinned,
    pinnedKeys,
    pinnedBlockIds,
    pinnedDockExpanded,
    setPinnedDockExpanded,
    activePinnedId,
    setActivePinnedId,
    pinnedLightboxOpen,
    setPinnedLightboxOpen,
    togglePinVisual,
    unpinVisual,
    clearPaperVisuals,
  };
}
