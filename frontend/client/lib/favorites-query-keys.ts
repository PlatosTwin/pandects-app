// The app-wide favorites provider does not need the route-specific key factories.
export const favoriteKeys = {
  all: ["favorites"] as const,
  /** The user's whole favorites list (Favorites page). */
  list: (userId: string | null) => ["favorites", "list", userId] as const,
  byType: (userId: string, itemType: string) => ["favorites", "list", userId, itemType] as const,
  excerpts: (userId: string | null) => ["favorites", "list", userId, "excerpt"] as const,
  tags: (userId: string | null) => ["favorites", "tags", userId] as const,
  swatches: (userId: string | null) => ["favorites", "swatches", userId] as const,
  projects: (userId: string | null) => ["favorites", "projects", userId] as const,
  /** Batched agreement metadata for the Favorites page. */
  agreementMetadata: (agreementUuids: readonly string[]) =>
    ["favorites", "agreement-metadata", agreementUuids] as const,
  /** Batched section details for the Favorites page. */
  sectionDetails: (sectionUuids: readonly string[]) =>
    ["favorites", "section-details", sectionUuids] as const,
} as const;
