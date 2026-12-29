import { useState } from "react";
import { isExcerptLocation } from "./excerpt-location";
import type { Passage } from "./use-excerpt-selection";

export interface ExcerptDraft extends Passage {
  id: string;
}

type PassageKey = Pick<Passage, "quote" | "location">;

// The same offsets can hold different text after a filing is corrected.
export function sameExcerpt(candidate: { quote?: unknown; location?: unknown } | null, passage: PassageKey) {
  const a = candidate?.location;
  const b = passage.location;
  return candidate?.quote === passage.quote && isExcerptLocation(a) && a.region === b.region &&
    a.start.kind === b.start.kind && a.start.key === b.start.key && a.start.offset === b.start.offset &&
    a.end.kind === b.end.kind && a.end.key === b.end.key && a.end.offset === b.end.offset;
}

/** Pins belong to one signed-in reading session. They never write to Favorites. */
export function useExcerptPins(userId: string | undefined, agreementUuid: string) {
  const [scope, setScope] = useState({ userId, agreementUuid });
  const [items, setItems] = useState<ExcerptDraft[]>([]);
  if (scope.userId !== userId || scope.agreementUuid !== agreementUuid) {
    setScope({ userId, agreementUuid });
    setItems([]);
  }

  return {
    items,
    find: (passage: PassageKey) => items.find(item => sameExcerpt(item, passage)),
    pin: (item: ExcerptDraft) => {
      setItems(current => [item, ...current.filter(p => !sameExcerpt(p, item))]);
    },
    unpin: (id: string) => setItems(current => current.filter(item => item.id !== id)),
  };
}

export type ExcerptPins = ReturnType<typeof useExcerptPins>;
