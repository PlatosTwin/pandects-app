import { useLayoutEffect, useState } from "react";
import { useLocation } from "react-router-dom";

/**
 * The user id and one-time code of an emailed link.
 *
 * A page opened from here sends this page's address as its referrer, and
 * analytics can read it. So the code moves from the address to the history
 * entry, where a reload still finds it. The router does not hear of the change:
 * that would count as a second page view.
 */
export function useEmailedLink() {
  const { search, state } = useLocation();
  const [link] = useState<{ userId: string; code: string }>(() => {
    const params = new URLSearchParams(search);
    const userId = params.get("user_id") ?? params.get("userID") ?? "";
    const code = params.get("code") ?? "";
    return userId || code ? { userId, code } : (state?.emailedLink ?? { userId, code });
  });
  useLayoutEffect(() => {
    const url = new URL(window.location.href);
    if (!url.searchParams.has("code")) return;
    for (const key of ["user_id", "userID", "code", "org_id"]) url.searchParams.delete(key);
    // The router reads its location state from `usr`.
    window.history.replaceState({ ...window.history.state, usr: { emailedLink: link } }, "", url);
  }, [link]);
  return link;
}
