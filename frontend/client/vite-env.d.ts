/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_DISABLE_ANALYTICS?: string;
  readonly VITE_GA_DEBUG_MODE?: string;
  readonly VITE_GA_MEASUREMENT_ID?: string;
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
