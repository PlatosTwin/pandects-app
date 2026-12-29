import type { ReactNode } from "react";
import {
  createContext,
  startTransition,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { useQueryClient } from "@tanstack/react-query";
import { toast } from "@/hooks/use-toast";
import { isApiError } from "@/lib/api/client";
import { writeLocalStorage } from "@/lib/storage";
import type { AuthUser } from "@/lib/auth-types";
import { clearSessionToken, getSessionToken } from "@/lib/auth-session";
import { fetchMe, logoutSession } from "@/lib/auth-api";
import { authSessionTransport } from "@/lib/auth-transport";
import { isAuthWakeupError, withAuthWakeRetry } from "@/lib/auth-wake";

type AuthStatus = "loading" | "unavailable" | "anonymous" | "authenticated";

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
  const [session_token, setSessionTokenState] = useState<string | null>(
    initialToken,
  );
  const [wakePending, setWakePending] = useState(false);
  const request = useRef<symbol | null>(null);

  const clearSession = useCallback(() => {
    request.current = null;
    if (transport === "bearer") clearSessionToken();
    setSessionTokenState(null);
    setUser(null);
    setStatus("anonymous");
    setWakePending(false);
  }, [transport]);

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
    [clearSession, transport],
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
  const recheck = useCallback(async () => {
    if (status === "loading" || status === "unavailable") return reload();
    const current = Symbol();
    request.current = current;
    try {
      const me = await withAuthWakeRetry(fetchMe);
      if (current !== request.current || me.user.id === user?.id) return;
      setUser(me.user);
      setStatus("authenticated");
      resetAccessQueries();
    } catch (error) {
      if (current !== request.current || !isApiError(error) || error.status !== 401) return;
      clearSession();
      if (user) resetAccessQueries();
    }
  }, [clearSession, reload, resetAccessQueries, status, user]);

  useEffect(() => {
    void load(startTransition);
    return () => { request.current = null; };
  }, [load]);

  useEffect(() => {
    if (transport !== "cookie") return;
    const changed = (event: StorageEvent) => {
      if (event.key !== SESSION_CHANGE) return;
      if (event.newValue?.startsWith("logout:")) {
        clearSession();
        resetAccessQueries();
      } else {
        void recheck();
      }
    };
    const restored = (event: PageTransitionEvent) => {
      if (event.persisted) void recheck();
    };
    window.addEventListener("storage", changed);
    window.addEventListener("pageshow", restored);
    return () => {
      window.removeEventListener("storage", changed);
      window.removeEventListener("pageshow", restored);
    };
  }, [clearSession, recheck, resetAccessQueries, transport]);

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

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}
