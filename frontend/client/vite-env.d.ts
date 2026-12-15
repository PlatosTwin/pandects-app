/// <reference types="vite/client" />

// Every VITE_ variable the client reads. A new one also goes in .env.example
// and the Frontend table of ENVIRONMENT.md.
interface ImportMetaEnv {
  /** API origin. Unset: http://localhost:5113 in dev, https://api.pandects.org in a build. */
  readonly VITE_API_BASE_URL?: string;
  /** "cookie" (default) or "bearer". */
  readonly VITE_AUTH_SESSION_TRANSPORT?: string;
  /** "1" in dev shows the access-gated pages without an account. */
  readonly VITE_DISABLE_ACCESS_GATE?: string;
  readonly VITE_DISABLE_ANALYTICS?: string;
  readonly VITE_DISABLE_PANDA_EASTER_EGG?: string;
  readonly VITE_GA_DEBUG_MODE?: string;
  readonly VITE_GA_MEASUREMENT_ID?: string;
  readonly VITE_PANDA_END_STYLE?: string;
  readonly VITE_SMART_READER?: string;
  readonly VITE_TRANSACTION_CHARTS?: string;
}

declare global {
  interface Window {
    dataLayer: unknown[];
    gtag: (...args: unknown[]) => void;
  }
}

declare module "*.md?raw" {
  const content: string;
  export default content;
}

export {};
