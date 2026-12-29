import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { fetchCaptchaSiteKey } from "@/lib/auth-api";
import { withAuthWakeRetry } from "@/lib/auth-wake";
import { IS_SERVER_RENDER } from "@/lib/query-client";
import { keys } from "@/lib/query-keys";

export function useCaptcha(active: boolean) {
  const [token, setToken] = useState<string | null>(null);
  const [resetSignal, setResetSignal] = useState(0);
  const settings = useQuery({
    queryKey: keys.captchaSiteKey,
    queryFn: () => withAuthWakeRetry(fetchCaptchaSiteKey),
    enabled: active && !IS_SERVER_RENDER,
  });
  const config = active && !settings.isError ? settings.data : undefined;
  return {
    pending: active && (!config || (config.enabled && !token)),
    token: config?.enabled ? token ?? undefined : undefined,
    reset() {
      // Even a failed submission can consume a single-use token.
      if (token) {
        setToken(null);
        setResetSignal((value) => value + 1);
      }
    },
    field: {
      siteKey: config?.enabled ? config.site_key : undefined,
      retrySettings: active && settings.isError ? () => void settings.refetch() : undefined,
      onToken: setToken,
      resetSignal,
    },
  };
}
