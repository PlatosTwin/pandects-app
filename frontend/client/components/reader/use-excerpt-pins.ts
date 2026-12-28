import { useState } from "react";
import { isExcerptLocation, type ExcerptLocation } from "./excerpt-location";
import type { Passage } from "./use-excerpt-selection";

export interface ExcerptDraft extends Passage {
  id: string;
}

export function sameLocation(a: unknown, b: ExcerptLocation) {
  return isExcerptLocation(a) && a.region === b.region &&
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
    find: (location: ExcerptLocation) => items.find(item => sameLocation(item.location, location)),
    pin: (item: ExcerptDraft) => {
      setItems(current => [item, ...current.filter(p => !sameLocation(p.location, item.location))]);
    },
    unpin: (id: string) => setItems(current => current.filter(item => item.id !== id)),
  };
}

export type ExcerptPins = ReturnType<typeof useExcerptPins>;
