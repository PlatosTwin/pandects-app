// Company and law firm profiles, generated from the backend spec (shared/api.gen.ts).
import type { components } from "./api.gen";

type Schemas = components["schemas"];

// v1/entity-names
export type EntityNamesResponse = Schemas["EntityNamesResponse"];

// v1/entities/{kind}/{slug}
export type EntityProfile = Schemas["EntityProfileResponse"];
export type EntityDeal = Schemas["EntityDeal"];
export type EntityRanked = Schemas["EntityRanked"];
export type EntityKind = EntityProfile["kind"];
