import { useLayoutEffect, useState } from "react";
import { useLocation } from "react-router-dom";
import { readSessionStorage, removeSessionStorage, writeSessionStorage } from "@/lib/storage";

function readLink(query: string | null) {
  const params = new URLSearchParams(query ?? "");
  return {
    userId: params.get("user_id") ?? params.get("userID") ?? "",
    code: params.get("code") ?? "",
  };
}

/**
 * The user id and one-time code of an emailed link.
 *
 * A page opened from here sends this page's address as its referrer, and
 * analytics can read it. So the code moves from the address to this tab's
 * storage, where a reload still finds it. Call `forgetLink` when the code is
 * used. The router does not hear of the change: that would count as a second
 * page view.
 */
export function useEmailedLink() {
  const { pathname, search } = useLocation();
  const key = `pandects:emailed-link:${pathname}`;
  const [link] = useState(() => {
    const opened = readLink(search);
    return opened.userId || opened.code ? opened : readLink(readSessionStorage(key));
  });
  useLayoutEffect(() => {
    const url = new URL(window.location.href);
    if (!url.searchParams.has("code")) return;
    for (const param of ["user_id", "userID", "code", "org_id"]) url.searchParams.delete(param);
    writeSessionStorage(key, new URLSearchParams({ user_id: link.userId, code: link.code }).toString());
    window.history.replaceState(window.history.state, "", url);
  }, [key, link]);
  return { ...link, forgetLink: () => removeSessionStorage(key) };
}
