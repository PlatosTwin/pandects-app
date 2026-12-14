# Transaction structure chart format (schema version 2)

One JSON file per agreement, named `<agreement_uuid>.json`. The validator is `backend/services/transaction_chart_schema.py`. A file with any validation error is not accepted and is never served.

A chart states facts from the agreement. It holds no layout: the frontend decides where each box and arrow goes.

## Top level

| Field | Required | Meaning |
|---|---|---|
| `schema_version` | yes | Always `2`. |
| `agreement_uuid` | yes | The agreement's UUID. It must equal the file name. |
| `structure_type` | yes | One value from the list below. |
| `features` | no | Zero or more values from the list below. |
| `summary` | yes | One or two sentences (500 characters at most) that a deal lawyer would accept as the description of the structure. |
| `entities` | yes | 2 to 16 entities. |
| `steps` | yes | 1 to 8 steps, in the order they happen. |
| `ownership` | yes | Who owns whom, and during which steps. |
| `actions` | yes | What each step does. Every step has at least one action. |
| `consideration` | yes | What is paid, by whom, to whom. |
| `notes` | no | Up to 8 short facts that matter for the structure and fit nowhere else. |
| `uncertainty` | no | Up to 8 short statements of what the text leaves open or what you could not confirm. |
| `provenance` | no | `generator`, `brief_version`, `generated_at`. The harness fills it in. |

Unknown fields are errors.

`structure_type`:

| Value | Use it when |
|---|---|
| `reverse_triangular_merger` | A subsidiary of the buyer merges into the target. The target survives. |
| `forward_triangular_merger` | The target merges into a subsidiary of the buyer. The subsidiary survives. |
| `direct_merger` | The target merges into the buyer itself, or the buyer into the target. No merger subsidiary. |
| `two_step_merger` | A first merger followed by a second merger of the surviving company (often into an LLC). |
| `tender_offer_and_merger` | A tender or exchange offer followed by a back-end merger. |
| `double_dummy_merger` | A new holding company with two merger subsidiaries, one for each side. |
| `stock_purchase` | The buyer buys shares of a corporation from its holders. |
| `equity_purchase` | The buyer buys LLC or partnership interests. |
| `asset_purchase` | The buyer buys assets and takes on stated liabilities. |
| `de_spac` | A business combination with a special purpose acquisition company. |
| `scheme_of_arrangement` | A court-approved scheme or plan of arrangement. |
| `multi_step` | Several steps that no value above describes. |
| `other` | None of the above. Say why in `uncertainty`. |

`features`: `up_c`, `domestication`, `holding_company_reorganization`, `rollover`, `cvr`, `earnout`, `pipe`, `tax_receivable_agreement`, `spin_off`.

## Entities

```json
{"id": "parent", "name": "X Holdings I, Inc.", "term": "Parent",
 "role": "acquirer", "entity_type": "corporation",
 "jurisdiction": "Delaware", "note": null}
```

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | Lowercase letters, digits and `_`; starts with a letter; 32 characters at most. |
| `name` | yes | The legal name as the agreement prints it. For a group, a plain description such as "Company stockholders". |
| `term` | no | The agreement's defined term for the entity, without quotation marks or "the": `Parent`, `Merger Sub`, `Company`. |
| `role` | yes | See below. The role decides the side of the chart and the color. |
| `entity_type` | yes | `corporation`, `llc`, `limited_partnership`, `partnership`, `company` (a foreign or unspecified company), `trust`, `individual`, `group` (a class of holders), `business` (a division or a pool of assets), `other`. |
| `jurisdiction` | no | "Delaware", "Cayman Islands". Only when the agreement states it. |
| `note` | no | A few words (160 characters at most). |
| `formed_in` | no | The step id in which the entity first appears, for an entity that does not exist at signing. |
| `ceases_in` | no | The step id after which the entity is no longer part of the structure, for a reason other than merging out. The usual case is a group of holders who are cashed out. A merger sets this by itself for the merging entity. |

`role`: `acquirer`, `acquirer_parent` (a person or entity above the acquirer), `acquirer_holders`, `merger_sub`, `holdco` (a new holding company), `spac`, `spac_holders`, `sponsor`, `investor`, `target`, `target_holders`, `seller`, `target_subsidiary`, `operating_company`, `other`.

## Steps

```json
{"id": "merger", "title": "The Merger", "timing": "Effective Time",
 "description": "…", "sections": ["<section_uuid>", "…"]}
```

A step is one legal event that changes the structure. Events that happen at the same moment are one step. `title` is 80 characters at most, `description` 700. `sections` lists the UUIDs of the sections that provide for the step. A step with no section draws a warning.

The step id `post` is reserved. An action may not repeat an earlier action exactly.

## Ownership

```json
{"parent": "parent", "child": "sub", "label": "100%",
 "from_step": null, "until_step": "merger"}
```

- `from_step: null` means the edge exists at signing. `from_step: "x"` means step `x` creates it.
- `until_step: null` means the edge is part of the post-closing structure. `until_step: "x"` means step `x` ends it. The edge is still drawn in the picture of step `x`, because that picture shows the structure as the step begins.
- An edge may not outlive its entities. If the child merges out in step `x`, the edge needs `until_step: "x"` or an earlier step.
- `label` is short (40 characters at most): "100%", "Class A common stock", "about 15%". Leave it out when the agreement gives no figure.
- No ownership cycle may exist at any time.
- At least one entity must survive closing, so that a post-closing structure exists.

## Actions

```json
{"step": "merger", "kind": "merger", "from": "sub", "to": "company",
 "label": "Acquisition Sub merges with and into the Company",
 "survivor_term": "Surviving Corporation"}
```

| `kind` | `from` | `to` |
|---|---|---|
| `merger` | The entity that merges out and ends. | The entity that survives. |
| `share_transfer` | The holder that sells or tenders the equity. | The buyer. |
| `asset_transfer` | The seller of the assets. | The buyer. |
| `contribution` | The contributor. | The entity that receives the contribution. |
| `distribution` | The distributing entity. | The holders that receive it. |
| `issuance` | The issuer. | The recipient of the new equity. |
| `redemption` | The holder whose equity is redeemed. | The redeeming entity. |
| `conversion` | The entity. | The same entity (a domestication or conversion). |
| `other` | The acting entity. | The entity acted on. |

`survivor_term` is the agreement's term for the survivor of a merger ("Surviving Corporation"). `label` is 160 characters at most.

`becomes` is only for a `conversion`. It states what the entity is after the step, with one or more of `name`, `term`, `entity_type` and `jurisdiction`. Each field has the same meaning and limits as on the entity. Leave out a field that does not change or that the agreement does not state. The entity itself keeps its state at signing.

```json
{"step": "domestication", "kind": "conversion", "from": "spac", "to": "spac",
 "label": "Acquiror domesticates as a Delaware corporation",
 "becomes": {"name": "Beacon Street Group, Inc.",
             "entity_type": "corporation", "jurisdiction": "Delaware"}}
```

The page shows the entity as it was in the picture of the conversion step, and with the changes from `becomes` in every later picture. A conversion without `becomes` draws a warning.

## Consideration

```json
{"step": "merger", "kind": "cash", "from": "parent", "to": "holders",
 "label": "$54.20 per share in cash (Merger Consideration)"}
```

`kind`: `cash`, `stock`, `cash_and_stock`, `units`, `cvr`, `notes`, `assumed_liabilities`, `other`. `from` is the payer the agreement names. `label` states the amount or ratio as the agreement does.

## What the page draws

For each step, the page draws the structure as it stands when the step begins, with the step's actions and consideration as arrows. A last picture shows the post-closing structure: every entity that still exists and every ownership edge with `until_step: null`. Check that last picture in your head before you finish. It must be the structure a lawyer expects after closing.

## Storage

Accepted charts live as files (`valid/<agreement_uuid>.json` in a run folder). The serving table is defined in `transaction_charts.sql`: one row per agreement with the chart JSON.
