import { createContext, useContext } from "react";

// Key only editors with local drafts. A public page can keep its URL, results,
// and history guards mounted while a different account takes over the tab.
export const DraftOwnerContext = createContext(0);

export function useDraftOwner() {
  return useContext(DraftOwnerContext);
}
