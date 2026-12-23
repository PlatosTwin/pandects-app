import type { ReactNode } from "react";
import {
  createContext,
  startTransition,
  useCallback,
  useEffect,
  useMemo,
  useState,
} from "react";
import { useQueryClient } from "@tanstack/react-query";
import { toast } from "@/hooks/use-toast";
import type { AuthUser } from "@/lib/auth-types";
import { clearSessionToken, getSessionToken } from "@/lib/auth-session";
import { fetchMe, logoutSession } from "@/lib/auth-api";
import { authSessionTransport } from "@/lib/auth-transport";
import { isAuthWakeupError, withAuthWakeRetry } from "@/lib/auth-wake";

type AuthStatus = "loading" | "anonymous" | "authenticated";

interface AuthContextValue {
  status: AuthStatus;
  user: AuthUser | null;
  session_token: string | null;
  wakePending: boolean;
  refresh: () => Promise<void>;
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

  // `apply` commits each state update. The mount-time check passes
  // startTransition: its answer can land while a prerendered page is still
  // hydrating, and an urgent update then would discard the page's server HTML
  // and re-render it from scratch. Explicit refresh() calls (after sign-in)
  // apply immediately, so the page they navigate to sees the new status.
  const load = useCallback(
    async (apply: (update: () => void) => void) => {
      const token = transport === "bearer" ? getSessionToken() : null;
      apply(() => {
        setSessionTokenState(token);
        setStatus("loading");
        setWakePending(false);
      });

      try {
        const me = await withAuthWakeRetry(async () => {
          try {
            return await fetchMe();
          } catch (error) {
            if (isAuthWakeupError(error)) {
              apply(() => setWakePending(true));
            }
            throw error;
          }
        });
        apply(() => {
          setUser(me.user);
          setStatus("authenticated");
          setWakePending(false);
        });
      } catch {
        if (transport === "bearer") {
          clearSessionToken();
        }
        apply(() => {
          setSessionTokenState(null);
          setUser(null);
          setStatus("anonymous");
          setWakePending(false);
        });
      }
    },
    [transport],
  );

  const refresh = useCallback(async () => {
    await load((update) => update());
    resetAccessQueries();
  }, [load, resetAccessQueries]);

  useEffect(() => {
    void load(startTransition);
  }, [load]);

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
    } else if (transport === "bearer") {
      clearSessionToken();
    }
    setSessionTokenState(null);
    setUser(null);
    setStatus("anonymous");
    setWakePending(false);
    resetAccessQueries();
  }, [transport, resetAccessQueries]);

  const value = useMemo<AuthContextValue>(
    () => ({ status, user, session_token, wakePending, refresh, logout }),
    [status, user, session_token, wakePending, refresh, logout],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}
