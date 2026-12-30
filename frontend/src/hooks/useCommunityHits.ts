import { useEffect, useState } from "react";
import { communityInputs, lookupCommunity } from "../lib/community";
import type { CommunityCheckItem } from "../types/community";

export function useCommunityHits(inputs: readonly string[], enabled: boolean) {
  const key = enabled ? JSON.stringify(communityInputs(inputs)) : "[]";
  const [checked, setChecked] = useState<{ key: string; items: CommunityCheckItem[] }>({ key: "[]", items: [] });
  useEffect(() => {
    if (key === "[]") return;
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      const items = await lookupCommunity(JSON.parse(key) as string[], controller.signal);
      if (!controller.signal.aborted) setChecked({ key, items });
    }, 180);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [key]);
  return { items: checked.key === key ? checked.items : [], checking: key !== "[]" && checked.key !== key };
}
