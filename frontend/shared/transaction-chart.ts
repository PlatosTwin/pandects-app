/**
 * Transaction structure chart, schema version 2.
 *
 * Mirrors `backend/services/transaction_chart_schema.py`. The chart states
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
