import type { ReactNode } from "react";
import {
  Activity,
  createContext,
  startTransition,
  useCallback,
  useEffect,
  useEffectEvent,
  useMemo,
  useRef,
  useState,
} from "react";
import { useQueryClient, type Query } from "@tanstack/react-query";
import { DraftOwnerContext } from "@/hooks/use-draft-owner";
import { toast } from "@/hooks/use-toast";
import { isApiError, onRefusedChange } from "@/lib/api/client";
import { writeLocalStorage } from "@/lib/storage";
import type { AuthUser } from "@/lib/auth-types";
import { clearSessionToken, getSessionToken } from "@/lib/auth-session";
import { fetchMe, logoutSession } from "@/lib/session-api";
import { authSessionTransport } from "@/lib/auth-transport";
import { hasUnsavedText } from "@/lib/unsaved-text";
import { isAuthWakeupError, withAuthWakeRetry } from "@/lib/auth-wake";

type AuthStatus = "loading" | "unavailable" | "anonymous" | "authenticated";
type TabCheck = "checking" | "failed" | null;

// Only a change signal crosses tabs. Each tab checks the cookie with the server.
const SESSION_CHANGE = "pandects:session-change";

interface AuthContextValue {
  status: AuthStatus;
  user: AuthUser | null;
  session_token: string | null;
  wakePending: boolean;
  /** The page that stays open with its unsaved text although the session ended. */
  endedPath?: string;
  refresh: () => Promise<void>;
  retrySession: () => Promise<void>;
  logout: (reason?: "session-ended") => void;
}

export const AuthContext = createContext<AuthContextValue | null>(null);

// Sign-in opens a new tab, so this page keeps everything typed into it. The new
// tab's sign-in then wakes this one, which stays as it is for the same account.
// The login page checks `next`. Importing lib/auth-next would put it in the entry bundle.
const showSessionEnded = (refusedChange: boolean) => toast({
  title: "Your session ended",
  description: (
    <>
      {refusedChange ? "Your last change was not saved." : "Your note is not saved yet."} This page keeps what you typed.{" "}
      <a
        className="underline"
        href={`/login?next=${encodeURIComponent(location.href.slice(location.origin.length))}`}
        target="_blank"
        rel="noopener noreferrer"
      >
        Sign in again (opens in a new tab)
      </a>
      , then {refusedChange ? "try again" : "save it"}.
    </>
  ),
  variant: "destructive",
  duration: Infinity,
}).dismiss;

// The same URL can return a preview or full text, and different page sizes.
const dependsOnAccess = (query: Query) => query.meta?.dependsOnAccess === true;
/** Search results that a guest got already. To load them again can only lose them. */
const isGuestPage = ({ state }: Query) =>
  state.status !== "error" && (state.data as { access?: { tier?: string } } | undefined)?.access?.tier === "anonymous";

export function AuthProvider({ children }: { children: ReactNode }) {
  const queryClient = useQueryClient();
  const transport = authSessionTransport();

  const resetAccessQueries = useCallback((failedOnly = false) => {
    void queryClient.resetQueries({
      predicate: (query) => dependsOnAccess(query) && (!failedOnly || query.state.status === "error"),
    });
  }, [queryClient]);
  const initialToken = transport === "bearer" ? getSessionToken() : null;
  const [status, setStatus] = useState<AuthStatus>(
    transport === "cookie" || initialToken ? "loading" : "anonymous",
  );
  const [user, setUser] = useState<AuthUser | null>(null);
  // Preserve typing during the initial check and same-account recovery.
  const owner = status === "anonymous" ? null : user?.id;
  const [drafts, setDrafts] = useState({ owner, key: 0 });
  if (owner !== undefined && owner !== drafts.owner) {
    setDrafts({ owner, key: drafts.owner === undefined ? drafts.key : drafts.key + 1 });
  }
  const [session_token, setSessionTokenState] = useState<string | null>(
    initialToken,
  );
  const [wakePending, setWakePending] = useState(false);
  const request = useRef<symbol | null>(null);
  const [tabCheck, setTabCheck] = useState<TabCheck>(null);
  // Focus and reconnect can fire together before React commits either update.
  const tabPhase = useRef<TabCheck>(null);
  const markTab = useCallback((phase: TabCheck) => {
    tabPhase.current = phase;
    setTabCheck(phase);
  }, []);
  // The page's own check failed, and no other tab changed the cookie since. The
  // page then stays as it is until an answer comes, and keeps what it loaded.
  const ownCheckFailed = useRef(false);
  // One failed check may start one timer. The timer's own check starts no other,
  // until a page load, another tab, or a new connection allows it again.
  const timerAllowed = useRef(true);
  const [timer, setTimer] = useState<{ delay: number } | null>(null);
  const checkFailed = useCallback((error: unknown) => {
    markTab("failed");
    setStatus((last) => last === "authenticated" ? last : "unavailable");
    if (!timerAllowed.current) return;
    timerAllowed.current = false;
    // Another origin cannot read Retry-After. The server never asks for more than a minute.
    setTimer({ delay: isApiError(error) && error.status === 429 ? 60_000 : 5_000 });
  }, [markTab]);
  // The page of a refused change, or of a refused read while some text was unsaved,
  // until its session check ends. A confirmed 401 then keeps that page and its
  // text. AppLayout ends this on another page.
  const refusedOn = useRef<{ path: string; change: boolean } | null>(null);
  const [ended, setEnded] = useState<{ path: string; change: boolean } | null>(null);
  useEffect(() => ended ? showSessionEnded(ended.change) : undefined, [ended]);
  const releasePage = useCallback(() => {
    refusedOn.current = null;
    setEnded(null);
  }, []);

  const clearSession = useCallback(() => {
    request.current = null;
    markTab(null);
    releasePage();
    if (transport === "bearer") clearSessionToken();
    setSessionTokenState(null);
    setUser(null);
    setStatus("anonymous");
    setWakePending(false);
  }, [markTab, releasePage, transport]);

  // `apply` commits each state update. The mount-time check passes
  // startTransition: its answer can land while a prerendered page is still
  // hydrating, and an urgent update then would discard the page's server HTML
  // and re-render it from scratch. Explicit refresh() calls (after sign-in)
  // apply immediately, so the page they navigate to sees the new status.
  const load = useCallback(
    async (apply: (update: () => void) => void, afterLogin = false) => {
      const current = Symbol();
      request.current = current;
      timerAllowed.current = true;
      const token = transport === "bearer" ? getSessionToken() : null;
      apply(() => {
        markTab(null);
        releasePage();
        setSessionTokenState(token);
        setUser(null);
        setStatus("loading");
        setWakePending(false);
      });

      try {
        const me = await withAuthWakeRetry(async () => {
          try {
            return await fetchMe();
          } catch (error) {
            if (current === request.current && isAuthWakeupError(error)) {
              apply(() => setWakePending(true));
            }
            throw error;
          }
        });
        if (current !== request.current) {
          if (afterLogin) throw new Error("Session changed.");
          return;
        }
        apply(() => {
          setUser(me.user);
          setStatus("authenticated");
          setWakePending(false);
        });
      } catch (error) {
        // A failed connection says nothing about who owns this tab. Only a
        // confirmed 401 may discard a bearer token or enable guest history.
        if (current === request.current) {
          if (isApiError(error) && error.status === 401) apply(clearSession);
          else apply(() => {
            checkFailed(error);
            // After a sign-in, the sign-in page offers its own retry.
            if (afterLogin) markTab(null);
            ownCheckFailed.current = true;
            setWakePending(false);
          });
        }
        if (afterLogin) throw error;
      }
    },
    [checkFailed, clearSession, markTab, releasePage, transport],
  );

  const reload = useCallback(async () => {
    await load((update) => update());
    resetAccessQueries();
  }, [load, resetAccessQueries]);

  const notifyTabs = useCallback((action: "login" | "logout") => {
    if (transport === "cookie") writeLocalStorage(SESSION_CHANGE, `${action}:${Math.random()}`);
  }, [transport]);

  const refresh = useCallback(async () => {
    // The login response has already set the cookie, even if our check fails.
    notifyTabs("login");
    try {
      await load((update) => update(), true);
    } finally {
      resetAccessQueries();
    }
  }, [load, notifyTabs, resetAccessQueries]);

  // Background checks keep the current account mounted. A loading state here
  // would discard unsaved notes and one-time key dialogs on browser Back.
  const recheck = useCallback(async (changedTab = false) => {
    if (!changedTab && tabPhase.current) return;
    const own = changedTab && ownCheckFailed.current;
    // A page's own retry can also land while the page hydrates. See `load`.
    const apply = own ? startTransition : (update: () => void) => update();
    if (changedTab) {
      apply(() => {
        markTab("checking");
        if (status === "anonymous") setStatus("loading");
        setWakePending(false);
      });
    } else if (status === "loading" || status === "unavailable") return reload();
    const current = Symbol();
    request.current = current;
    try {
      const me = await withAuthWakeRetry(fetchMe);
      if (current !== request.current) return;
      apply(() => {
        markTab(null);
        releasePage();
        if (me.user.id === user?.id) return;
        setUser(me.user);
        setStatus("authenticated");
      });
      if (me.user.id !== user?.id) resetAccessQueries(own);
    } catch (error) {
      if (current !== request.current) return;
      if (!isApiError(error) || error.status !== 401) {
        if (!ended) refusedOn.current = null;
        if (changedTab) apply(() => checkFailed(error));
        return;
      }
      if (refusedOn.current && user && !changedTab) return setEnded({ ...refusedOn.current });
      apply(clearSession);
      // A guest keeps the place in the preview while it loads again.
      if (own) void queryClient.invalidateQueries({ predicate: (query) => dependsOnAccess(query) && !isGuestPage(query) });
      else if (user || changedTab) resetAccessQueries();
    }
  }, [checkFailed, clearSession, ended, markTab, queryClient, releasePage, reload, resetAccessQueries, status, user]);

  const retryTab = useCallback(() => {
    if (tabPhase.current === "failed") void recheck(true);
  }, [recheck]);

  useEffect(() => {
    void load(startTransition);
    return () => { request.current = null; };
  }, [load]);

  // A paused account waits for an event or its button.
  const timedCheck = useEffectEvent(() => { if (!user) retryTab(); });
  useEffect(() => {
    if (!timer) return;
    const id = setTimeout(timedCheck, timer.delay);
    return () => clearTimeout(id);
  }, [timer]);

  useEffect(() => {
    if (transport !== "cookie") return;
    const changed = (event: StorageEvent) => {
      if (event.key !== SESSION_CHANGE) return;
      ownCheckFailed.current = false;
      timerAllowed.current = true;
      // Another tab can change the cookie before the first check ever succeeds.
      setDrafts((old) => old.owner === undefined ? { ...old, key: old.key + 1 } : old);
      if (event.newValue?.startsWith("logout:")) {
        clearSession();
        resetAccessQueries();
      } else {
        void recheck(true);
      }
    };
    const restored = (event: PageTransitionEvent) => {
      if (!event.persisted) return;
      // A frozen page gets no storage events, so the cookie can be another one.
      ownCheckFailed.current = false;
      void recheck(tabPhase.current !== null);
    };
    // The event can come before the connection works, so a failure gets a timer.
    const connected = () => {
      timerAllowed.current = true;
      retryTab();
    };
    // A return to the tab fires both events, and offline a check fails at once.
    let lastReturn = 0;
    const returned = () => {
      if (document.hidden || Date.now() - lastReturn < 1_000) return;
      lastReturn = Date.now();
      retryTab();
    };
    window.addEventListener("storage", changed);
    window.addEventListener("pageshow", restored);
    window.addEventListener("online", connected);
    window.addEventListener("focus", returned);
    document.addEventListener("visibilitychange", returned);
    return () => {
      window.removeEventListener("storage", changed);
      window.removeEventListener("pageshow", restored);
      window.removeEventListener("online", connected);
      window.removeEventListener("focus", returned);
      document.removeEventListener("visibilitychange", returned);
    };
  }, [clearSession, recheck, resetAccessQueries, retryTab, transport]);

  useEffect(() => {
    if (!user) return;
    // A tab can stay open past session expiry. Confirm a private query's 401
    // against the current session before clearing the page or any drafts.
    let checking = false;
    return queryClient.getQueryCache().subscribe((event) => {
      if (checking || event.type !== "updated" || event.action.type !== "error") return;
      const [scope] = event.query.queryKey;
      const { error } = event.action;
      if ((scope !== "account" && scope !== "favorites") || !isApiError(error) || error.status !== 401) return;
      checking = true;
      // As for a refused change below: a new tab can sign in only a cookie session.
      if (transport === "cookie" && hasUnsavedText()) {
        refusedOn.current ??= { path: window.location.pathname, change: false };
      }
      void recheck().finally(() => { checking = false; });
    });
  }, [queryClient, recheck, transport, user]);

  useEffect(() => {
    // A bearer token lives in one tab's memory, so a new tab cannot sign this one in.
    if (!user || transport !== "cookie") return;
    return onRefusedChange(() => {
      refusedOn.current = { path: window.location.pathname, change: true };
      void recheck();
    });
  }, [recheck, transport, user]);

  const logout = useCallback(async (reason?: "session-ended") => {
    // Account deletion and sign-out everywhere already ended the session.
    if (transport === "cookie" && reason !== "session-ended") {
      // Wait for the cookie to clear before refetching public previews.
      try {
        await logoutSession();
      } catch {
        toast({ title: "Could not sign out. Please try again.", variant: "destructive" });
        return;
      }
    }
    clearSession();
    notifyTabs("logout");
    resetAccessQueries();
  }, [clearSession, transport, resetAccessQueries, notifyTabs]);

  const value = useMemo<AuthContextValue>(
    () => ({ status, user, session_token, wakePending, endedPath: ended?.path, refresh, retrySession: reload, logout }),
    [status, user, session_token, wakePending, ended, refresh, reload, logout],
  );

  // Keep drafts mounted but suspend their effects until we know the owner.
  // Anonymous tabs can still read public pages without recording history.
  const paused = Boolean(user && tabCheck);
  return (
    <AuthContext.Provider value={value}>
      <DraftOwnerContext.Provider value={drafts.key}>
        <Activity mode={paused ? "hidden" : "visible"}>{children}</Activity>
      </DraftOwnerContext.Provider>
      {paused && (
        <div className="app-frame grid justify-items-start gap-4 py-10">
          {tabCheck === "failed" ? (
            <>
              <p role="alert">Sign-in changed in another tab. We couldn’t check your session.</p>
              <button className="underline" onClick={retryTab}>Try again</button>
            </>
          ) : <p role="status">Checking your session…</p>}
        </div>
      )}
    </AuthContext.Provider>
  );
}
