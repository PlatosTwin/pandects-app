import { useState } from "react";
import { isExcerptLocation, type ExcerptLocation } from "./excerpt-location";
import type { Passage } from "./use-excerpt-selection";

export interface ExcerptDraft extends Passage {
  id: string;
}

type PassageKey = Pick<Passage, "quote" | "location">;

function place({ region, start, end }: ExcerptLocation) {
  return JSON.stringify([region, start.kind, start.key, start.offset, end.kind, end.key, end.offset]);
}

// Safari puts two line breaks between a heading and its text, and Chrome puts one.
const letters = (quote: string) => quote.replace(/\s+/g, "");

/** One name for a passage in every browser. */
export function passageKey({ quote, location }: PassageKey) {
  return place(location) + letters(quote);
}

// The same offsets can hold different text after a filing is corrected.
export function sameExcerpt(candidate: { quote?: unknown; location?: unknown } | null, passage: PassageKey) {
  const { quote, location } = candidate ?? {};
  return typeof quote === "string" && isExcerptLocation(location) &&
    place(location) === place(passage.location) && letters(quote) === letters(passage.quote);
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
