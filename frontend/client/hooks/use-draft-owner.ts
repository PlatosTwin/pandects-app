import { createContext, useContext, useState } from "react";

// Key only editors with local drafts. A public page can keep its URL, results,
// and history guards mounted while a different account takes over the tab.
export const DraftOwnerContext = createContext(0);

export function useDraftOwner() {
  return useContext(DraftOwnerContext);
}

// When a draft lives in a larger view, reset its local state before paint
// without remounting the document or losing the user's place.
export function useResetDraftOnOwnerChange(reset: () => void) {
  const owner = useDraftOwner();
  const [previous, setPrevious] = useState(owner);
  if (previous !== owner) {
    setPrevious(owner);
    reset();
  }
}
