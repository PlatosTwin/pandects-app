import { useEffect, useState } from "react";
import { useLocation, useNavigationType } from "react-router-dom";
import { useDraftOwner } from "@/hooks/use-draft-owner";
import type { CommittedSearch } from "@/hooks/use-search";
import {
  comparisonOnReturn,
  loadCompareSelection,
  saveCompareSelection,
  showComparison,
} from "@/lib/tax-compare-handoff";

interface TaxSelection {
  committed: CommittedSearch | null;
  selectedResults: Set<string>;
  isSelectionPending: boolean;
  actions: { selectWhenLoaded: (ids: readonly string[]) => void };
}

/**
 * Select the compared clauses again when the user returns from a comparison.
 * Later changes to that selection are stored with the comparison, so another
 * trip to it and back returns what the user last left here.
 */
export function useComparedSelection(
  { committed, selectedResults, isSelectionPending, actions: { selectWhenLoaded } }: TaxSelection,
  inTaxMode: boolean,
  /** User id, null for a guest, or undefined until the session check answers. */
  owner: string | null | undefined,
) {
  const location = useLocation();
  const navigationType = useNavigationType();
  const draftKey = useDraftOwner();
  const [returning, setReturning] = useState(() =>
    comparisonOnReturn(navigationType === "POP" ? location.key : null, location.state?.fromComparison),
  );
  const [restored, setRestored] = useState<string | null>(null);
  useEffect(() => showComparison(null), []);

  // Any later search in this visit starts its own selection.
  const onFirstSearch = inTaxMode && committed?.nonce === 1;
  if (returning && onFirstSearch && owner !== undefined) {
    setReturning(null);
    const selection = loadCompareSelection(returning, owner, draftKey);
    // A slow session check can answer after the user has started a new selection.
    if (selection && selectedResults.size === 0) {
      selectWhenLoaded(selection);
      setRestored(returning);
    }
  }

  useEffect(() => {
    if (!restored || !onFirstSearch || owner === undefined || isSelectionPending) return;
    saveCompareSelection(restored, owner, draftKey, [...selectedResults]);
  }, [restored, onFirstSearch, owner, draftKey, isSelectionPending, selectedResults]);
}
