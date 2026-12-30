import type { ReactNode } from "react";
import {
  Activity,
  createContext,
  startTransition,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { useQueryClient } from "@tanstack/react-query";
import { DraftOwnerContext } from "@/hooks/use-draft-owner";
import { toast } from "@/hooks/use-toast";
import { isApiError, onRefusedChange } from "@/lib/api/client";
import { writeLocalStorage } from "@/lib/storage";
import type { AuthUser } from "@/lib/auth-types";
import { clearSessionToken, getSessionToken } from "@/lib/auth-session";
import { fetchMe, logoutSession } from "@/lib/auth-api";
import { authSessionTransport } from "@/lib/auth-transport";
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
  refresh: () => Promise<void>;
  retrySession: () => Promise<void>;
  logout: (reason?: "account-deleted") => void;
}

export const AuthContext = createContext<AuthContextValue | null>(null);

// The login page checks `next` itself. Importing lib/auth-next would put it in the entry bundle.
const loginHref = () => {
  const { pathname, search, hash } = window.location;
  return `/login?next=${encodeURIComponent(pathname + search + hash)}`;
};

// Sign-in opens a new tab, so this page keeps everything typed into it. The new
// tab's sign-in then wakes this one, which stays as it is for the same account.
function showSessionEnded() {
  return toast({
    title: "Your session ended",
    description: (
      <>
        Your last change was not saved. This page keeps what you typed.{" "}
        <a
          className="underline"
          href={loginHref()}
          target="_blank"
          rel="noopener noreferrer"
          onClick={(event) => { event.currentTarget.href = loginHref(); }}
        >
          Sign in again (opens in a new tab)
        </a>
        , then try again.
      </>
    ),
    variant: "destructive",
    duration: Infinity,
  }).dismiss;
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const queryClient = useQueryClient();
  const transport = authSessionTransport();

  // The same URL can return a preview or full text, and different page sizes.
  const resetAccessQueries = useCallback(() => {
    void queryClient.resetQueries({
      predicate: (query) => query.meta?.dependsOnAccess === true,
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
  // Set from a refused change until its session check ends. A confirmed 401
  // then leaves the page and its unsaved text in place.
  const keepPage = useRef(false);
  const dismissEnded = useRef<(() => void) | null>(null);
  const releasePage = useCallback(() => {
    keepPage.current = false;
    dismissEnded.current?.();
    dismissEnded.current = null;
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
            setStatus("unavailable");
            setWakePending(false);
          });
        }
        if (afterLogin) throw error;
      }
    },
    [clearSession, markTab, releasePage, transport],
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
    if (changedTab) {
      markTab("checking");
      if (!user) setStatus("loading");
      setWakePending(false);
    } else if (status === "loading" || status === "unavailable") return reload();
    const current = Symbol();
    request.current = current;
    try {
      const me = await withAuthWakeRetry(fetchMe);
      if (current !== request.current) return;
      markTab(null);
      releasePage();
      if (me.user.id === user?.id) return;
      setUser(me.user);
      setStatus("authenticated");
      resetAccessQueries();
    } catch (error) {
      if (current !== request.current) return;
      if (!isApiError(error) || error.status !== 401) {
        keepPage.current = dismissEnded.current !== null;
        if (changedTab) {
          markTab("failed");
          if (!user) setStatus("unavailable");
        }
        return;
      }
      if (keepPage.current && user && !changedTab) {
        dismissEnded.current = showSessionEnded();
        return;
      }
      clearSession();
      if (user) resetAccessQueries();
    }
  }, [clearSession, markTab, releasePage, reload, resetAccessQueries, status, user]);

  const retryTab = useCallback(() => {
    if (tabPhase.current === "failed") void recheck(true);
  }, [recheck]);

  useEffect(() => {
    void load(startTransition);
    return () => { request.current = null; };
  }, [load]);

  useEffect(() => {
    if (transport !== "cookie") return;
    const changed = (event: StorageEvent) => {
      if (event.key !== SESSION_CHANGE) return;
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
      if (event.persisted) void recheck();
    };
    window.addEventListener("storage", changed);
    window.addEventListener("pageshow", restored);
    window.addEventListener("online", retryTab);
    window.addEventListener("focus", retryTab);
    return () => {
      window.removeEventListener("storage", changed);
      window.removeEventListener("pageshow", restored);
      window.removeEventListener("online", retryTab);
      window.removeEventListener("focus", retryTab);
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
      void recheck().finally(() => { checking = false; });
    });
  }, [queryClient, recheck, user]);

  useEffect(() => {
    // A bearer token lives in one tab's memory, so a new tab cannot sign this one in.
    if (!user || transport !== "cookie") return;
    return onRefusedChange(() => {
      keepPage.current = true;
      void recheck();
    });
  }, [recheck, transport, user]);

  const logout = useCallback(async (reason?: "account-deleted") => {
    // Account deletion already revoked the session and cleared both cookies.
    if (transport === "cookie" && reason !== "account-deleted") {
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
    () => ({ status, user, session_token, wakePending, refresh, retrySession: reload, logout }),
    [status, user, session_token, wakePending, refresh, reload, logout],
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
