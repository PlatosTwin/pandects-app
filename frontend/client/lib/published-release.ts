import { API_BASE_URL } from "@/lib/api-config";

declare const __PUBLISHED_RELEASE__: { count: number; sections: number; version: string };

// Only the public API corresponds to the snapshot shipped with this build.
export const published = API_BASE_URL === "https://api.pandects.org" ? __PUBLISHED_RELEASE__ : null;
