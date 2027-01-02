import { useEffect, useRef, useState } from "react";

import { Button } from "@/components/ui/button";

declare global {
  interface Window {
    turnstile?: {
      render: (
        container: string | HTMLElement,
        params: {
          sitekey: string;
          theme?: "light" | "dark" | "auto";
          callback?: (token: string) => void;
          "expired-callback"?: () => void;
          "error-callback"?: () => void;
        },
      ) => string;
      remove: (widgetId: string) => void;
      reset: (widgetId: string) => void;
    };
  }
}

let loading: Promise<void> | undefined;

function ensureTurnstileScript(): Promise<void> {
  if (typeof window.turnstile?.render === "function") return Promise.resolve();
  if (loading) return loading;

  // Strict Mode and route changes can mount a second widget during the same load.
  loading = new Promise<void>((resolve, reject) => {
    const script = document.createElement("script");
    script.src = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";
    script.async = true;
    script.dataset.turnstile = "true";
    const timeout = window.setTimeout(fail, 15000);
    function fail() {
      window.clearTimeout(timeout);
      script.remove();
      reject(new Error("Turnstile load failed"));
    }
    script.onerror = fail;
    script.onload = () => {
      if (typeof window.turnstile?.render !== "function") return fail();
      window.clearTimeout(timeout);
      resolve();
    };
    document.head.appendChild(script);
  }).finally(() => {
    loading = undefined;
  });
  return loading;
}

type WidgetProps = {
  siteKey?: string;
  retrySettings?: () => void;
  onToken: (token: string | null) => void;
  resetSignal: number;
};

export function TurnstileWidget({ siteKey, retrySettings, ...props }: WidgetProps) {
  const [attempt, setAttempt] = useState(0);
  if (retrySettings) return <CaptchaRetry retry={retrySettings} />;
  if (!siteKey) return null;
  return (
    <Challenge
      key={siteKey + ":" + attempt}
      siteKey={siteKey}
      retry={() => setAttempt((value) => value + 1)}
      {...props}
    />
  );
}

function CaptchaRetry({ retry }: { retry: () => void }) {
  return (
    <div role="alert" className="text-sm text-destructive">
      Could not load CAPTCHA.{" "}
      <Button type="button" variant="link" onClick={retry}>Retry CAPTCHA</Button>
    </div>
  );
}

function Challenge({ siteKey, onToken, retry, resetSignal }: {
  siteKey: string;
  onToken: WidgetProps["onToken"];
  retry: () => void;
  resetSignal: number;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const widgetIdRef = useRef<string | null>(null);
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");

  useEffect(() => {
    const id = widgetIdRef.current;
    if (id && resetSignal) window.turnstile?.reset(id);
  }, [resetSignal]);

  useEffect(() => {
    let active = true;
    onToken(null);
    const fail = () => {
      if (!active) return;
      active = false;
      onToken(null);
      setStatus("error");
    };
    void ensureTurnstileScript()
      .then(() => {
        if (!active) return;
        const container = containerRef.current;
        const api = window.turnstile;
        if (!container || !api) return fail();
        widgetIdRef.current = api.render(container, {
          sitekey: siteKey,
          theme: "auto",
          callback: (token) => { if (active) onToken(token); },
          "expired-callback": () => { if (active) onToken(null); },
          "error-callback": fail,
        });
        if (active) setStatus("ready");
      })
      .catch(fail);

    return () => {
      active = false;
      const id = widgetIdRef.current;
      if (id) window.turnstile?.remove(id);
      widgetIdRef.current = null;
      onToken(null);
    };
  }, [siteKey, onToken]);

  return (
    <div className="grid gap-2">
      <div ref={containerRef} hidden={status === "error"} />
      {status === "loading" && (
        <div className="text-xs text-muted-foreground">Loading CAPTCHA…</div>
      )}
      {status === "error" && <CaptchaRetry retry={retry} />}
    </div>
  );
}
