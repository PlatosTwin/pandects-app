/**
 * Transaction structure chart, schema version 2.
 *
 * Mirrors `backend/services/transaction_chart_schema.py`, and
 * `transaction-chart.contract.spec.ts` fails when the two differ. The chart states
 * facts only (entities, ownership over time, steps, actions, consideration).
 * Layout is computed in `client/lib/transaction-chart-layout.ts`.
 */

export type StructureType =
  | "reverse_triangular_merger"
  | "forward_triangular_merger"
  | "direct_merger"
  | "two_step_merger"
  | "tender_offer_and_merger"
  | "double_dummy_merger"
  | "stock_purchase"
  | "equity_purchase"
  | "asset_purchase"
  | "de_spac"
  | "scheme_of_arrangement"
  | "multi_step"
  | "other";

export type StructureFeature =
  | "up_c"
  | "domestication"
  | "holding_company_reorganization"
  | "rollover"
  | "cvr"
  | "earnout"
  | "pipe"
  | "tax_receivable_agreement"
  | "spin_off";

export type EntityRole =
  | "acquirer"
  | "acquirer_parent"
  | "acquirer_holders"
  | "merger_sub"
  | "holdco"
  | "spac"
  | "spac_holders"
  | "sponsor"
  | "investor"
  | "target"
  | "target_holders"
  | "seller"
  | "target_subsidiary"
  | "operating_company"
  | "other";

export type EntityType =
  | "corporation"
  | "llc"
  | "limited_partnership"
  | "partnership"
  | "company"
  | "trust"
  | "individual"
  | "group"
  | "business"
  | "other";

export type ActionKind =
  | "merger"
  | "share_transfer"
  | "asset_transfer"
  | "contribution"
  | "distribution"
  | "issuance"
  | "redemption"
  | "conversion"
  | "other";

export type ConsiderationKind =
  | "cash"
  | "stock"
  | "cash_and_stock"
  | "units"
  | "cvr"
  | "notes"
  | "assumed_liabilities"
  | "other";

export interface ChartEntity {
  id: string;
  name: string;
  /** The agreement's defined term, e.g. "Parent". */
  term: string | null;
  role: EntityRole;
  entity_type: EntityType;
  jurisdiction: string | null;
  note: string | null;
  /** Step id in which the entity first appears; null = exists at signing. */
  formed_in: string | null;
  /** Step id after which the entity is gone; null = part of the post-closing structure. */
  ceases_in: string | null;
}

export interface ChartStep {
  id: string;
  order: number;
  title: string;
  description: string;
  timing: string | null;
  /** Section UUIDs of the agreement that provide for the step. */
  sections: string[];
}

export interface ChartOwnership {
  parent: string;
  child: string;
  label: string | null;
  /** Step that creates the edge; null = exists at signing. */
  from_step: string | null;
  /** Step that ends the edge; null = part of the post-closing structure. */
  until_step: string | null;
}

/** What a conversion makes of an entity. A field left null does not change. */
export interface ChartEntityChange {
  name: string | null;
  term: string | null;
  entity_type: EntityType | null;
  jurisdiction: string | null;
}

export interface ChartAction {
  step: string;
  kind: ActionKind;
  from: string;
  to: string;
  label: string;
  survivor_term: string | null;
  /** Only on a conversion: the entity's state after the step. */
  becomes?: ChartEntityChange | null;
}

export interface ChartConsideration {
  step: string;
  kind: ConsiderationKind;
  from: string;
  to: string;
  label: string;
}

export interface TransactionChart {
  schema_version: 2;
  agreement_uuid: string;
  structure_type: StructureType;
  features: StructureFeature[];
  summary: string;
  entities: ChartEntity[];
  steps: ChartStep[];
  ownership: ChartOwnership[];
  actions: ChartAction[];
  consideration: ChartConsideration[];
  notes: string[];
  uncertainty: string[];
  provenance: {
    generator: string | null;
    brief_version: string | null;
    generated_at: string | null;
  } | null;
}

export interface TransactionChartResponse {
  agreement_uuid: string;
  status: "ok" | "not_available";
  chart: TransactionChart | null;
  agreement: {
    target: string | null;
    acquirer: string | null;
    filing_date: string | null;
    deal_type: string | null;
  };
  /** True when a signed-out request got a preview: the first step only. */
  is_redacted: boolean;
  /** How many steps the preview leaves out. */
  hidden_steps: number;
}

export const STRUCTURE_TYPE_LABELS: Record<StructureType, string> = {
  reverse_triangular_merger: "Reverse triangular merger",
  forward_triangular_merger: "Forward triangular merger",
  direct_merger: "Direct merger",
  two_step_merger: "Two-step merger",
  tender_offer_and_merger: "Tender offer and second-step merger",
  double_dummy_merger: "Double-dummy merger",
  stock_purchase: "Stock purchase",
  equity_purchase: "Equity purchase",
  asset_purchase: "Asset purchase",
  de_spac: "De-SPAC business combination",
  scheme_of_arrangement: "Scheme of arrangement",
  multi_step: "Multi-step transaction",
  other: "Other structure",
};

export const STRUCTURE_FEATURE_LABELS: Record<StructureFeature, string> = {
  up_c: "Up-C",
  domestication: "Domestication",
  holding_company_reorganization: "Holding company reorganization",
  rollover: "Rollover",
  cvr: "CVR",
  earnout: "Earnout",
  pipe: "PIPE",
  tax_receivable_agreement: "Tax receivable agreement",
  spin_off: "Spin-off",
};

export const ACTION_KIND_LABELS: Record<ActionKind, string> = {
  merger: "Merger",
  share_transfer: "Equity transfer",
  asset_transfer: "Asset transfer",
  contribution: "Contribution",
  distribution: "Distribution",
  issuance: "Issuance",
  redemption: "Redemption",
  conversion: "Conversion",
  other: "Action",
};

export const CONSIDERATION_KIND_LABELS: Record<ConsiderationKind, string> = {
  cash: "Cash",
  stock: "Stock",
  cash_and_stock: "Cash and stock",
  units: "Units",
  cvr: "CVR",
  notes: "Notes",
  assumed_liabilities: "Assumed liabilities",
  other: "Consideration",
};

export const ENTITY_TYPE_LABELS: Record<EntityType, string | null> = {
  corporation: "corporation",
  llc: "LLC",
  limited_partnership: "limited partnership",
  partnership: "partnership",
  company: "company",
  trust: "trust",
  individual: "individual",
  group: null,
  business: "business",
  other: null,
};

export const ENTITY_ROLE_LABELS: Record<EntityRole, string> = {
  acquirer: "Acquirer",
  acquirer_parent: "Owner of acquirer",
  acquirer_holders: "Acquirer holders",
  merger_sub: "Merger subsidiary",
  holdco: "Holding company",
  spac: "SPAC",
  spac_holders: "SPAC holders",
  sponsor: "Sponsor",
  investor: "Investor",
  target: "Target",
  target_holders: "Target holders",
  seller: "Seller",
  target_subsidiary: "Target subsidiary",
  operating_company: "Operating company",
  other: "Party",
};

/**
 * One plain sentence or two for each structure type, shown when a reader
 * points at the chip. The wording follows the table in
 * `backend/transaction_charts/CHART_FORMAT.md`. Null: the label says it all.
 */
export const STRUCTURE_TYPE_DEFINITIONS: Record<StructureType, string | null> =
  {
    reverse_triangular_merger:
      "A subsidiary of the acquirer merges into the target. The target survives as a subsidiary of the acquirer.",
    forward_triangular_merger:
      "The target merges into a subsidiary of the acquirer. The subsidiary survives, and the target ceases to exist.",
    direct_merger:
      "The target and the acquirer merge with each other. No merger subsidiary takes part.",
    two_step_merger:
      "A first merger, followed by a second merger of the company that survives the first.",
    tender_offer_and_merger:
      "The acquirer offers to buy the target's shares from its holders. A merger then takes out the shares that were not tendered.",
    double_dummy_merger:
      "A new holding company forms two merger subsidiaries. One merges with each side, and both sides end up under the holding company.",
    stock_purchase:
      "The acquirer buys the shares of a corporation from its holders.",
    equity_purchase:
      "The acquirer buys the interests of an LLC or a partnership from its holders.",
    asset_purchase:
      "The acquirer buys stated assets and takes on stated liabilities. It does not buy the seller itself.",
    de_spac:
      "A special purpose acquisition company (SPAC) is a listed shell that raised cash to buy a business. It combines with a private company, which becomes public as a result.",
    scheme_of_arrangement:
      "A transaction that takes effect under a plan approved by a court and by the target's holders.",
    multi_step: null,
    other: null,
  };

/** The same for each feature chip. */
export const STRUCTURE_FEATURE_DEFINITIONS: Record<StructureFeature, string> = {
  up_c: "A public corporation holds its business through an LLC or a partnership. The earlier owners keep units of that entity, which they can later exchange for the corporation's shares.",
  domestication:
    "A company changes its place of incorporation, for example from the Cayman Islands to Delaware, and remains the same legal entity.",
  holding_company_reorganization:
    "A new parent company is placed above an existing company. The existing company's holders become holders of the new parent.",
  rollover:
    "Some existing holders keep or exchange their equity for equity in the buyer's structure, in place of cash.",
  cvr: "Contingent value right: a right to a further payment if a stated event occurs after closing.",
  earnout:
    "Further consideration that is paid or issued only if stated targets are met after closing.",
  pipe: "Private investment in public equity: investors buy shares of the public company in a private sale that closes with the transaction.",
  tax_receivable_agreement:
    "The company agrees to pay earlier owners a share of the tax savings that it realizes from the transaction.",
  spin_off:
    "A company distributes the shares of a subsidiary or business to its own holders.",
};
