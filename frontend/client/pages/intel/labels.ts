import type { EntityKind, EntityDeal } from "@shared/entities";

export type Role = EntityDeal["roles"][number];

/** How a role reads: a company was a party, a law firm advised one. */
export const ROLE_LABELS: Record<EntityKind, Record<Role, string>> = {
  company: { target: "As target", acquirer: "As acquirer" },
  firm: { target: "Target counsel", acquirer: "Acquirer counsel" },
};
