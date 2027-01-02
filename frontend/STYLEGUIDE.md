# Frontend Style Guide

Working reference for the design system as implemented. Tokens live in
`client/global.css` and `../branding/surfaces.css`, the Tailwind theme in `tailwind.config.ts`, chart colors
in `client/lib/chart-palette.ts`, badges in `client/components/ui/badge.tsx`.

## Daylight

Pandects leads with its dataset. The home page pairs the processed agreement
count with three ways to get the data. Keep MCP first, REST API second and
the database download third. Browse deals and the example agreement follow.
Search stays in the navigation. The deep blue band belongs to the yearly chart
and release history. The example agreement sits below it on one more
rounded blue-gray panel, with the same outer edges and the same gap.
Other pages use quiet dividers, navy links and occasional vermilion figures on
warm white.

Use `SplitIntro` when the page pairs a short introduction with actions or
figures. Home, About, Bulk data, Feedback and Support share the same frame.
The right column sits on one rounded blue-gray panel. Keep its rows
together and raise only the hovered or focused action. The lines beside a raised
action disappear at once and fade back with its card. On Home, the example row
rests on a pale tint of the search highlight color, which marks the quoted words
in the example below. At 820px and below,
the panel moves under the introduction. The navy panel shares its outer
inset. Keep both panels aligned with the navigation inside those edges. Keep the route's loading layout in sync with this
frame through the `shell` property in `client/lib/routes.tsx`.

Use `ActionLink` for external actions and `data-access` for other actions in
the same list. Each row has an icon, a label, supporting text and one
trailing arrow or action. Separate adjacent rows with a single line.
Rows are at least 85px tall on desktop and 72px on phones. Keep the year
control operable with a keyboard and touch.

## Typography

Base font is Geist with an Inter Variable fallback (`body` in `global.css`).
The self-hosted `client/brand.css` bundles the panda and the Latin face from
`client/fonts/geist.css` so both appear on the first paint. Other character sets
load on demand. Keep the variable weights and license with any font update.
`font-mono` is Tailwind's default mono stack — used for IDs, file formats, and
pipeline/code identifiers. Root font size is 16.5px, so rem-based sizes render
slightly larger than Tailwind's nominal px values; the arbitrary `text-[Npx]`
sizes below are exact.

### Standard scale (rem-based)

| Class | Role |
|-------|------|
| `text-5xl` / `text-4xl` | Large data figures |
| `text-3xl` | `h1` default (semibold, `-0.043em` tracking, set globally) |
| `text-2xl` | Section headers (`SectionHeader.tsx`) |
| `text-xl` | `h2` default (semibold, `-0.033em`); card titles |
| `text-lg` | `h3` default (semibold, `-0.023em`); result titles |
| `text-base` | Emphasized body, mobile result titles |
| `text-sm` | Default body/UI text (most common size) |
| `text-xs` | Secondary UI text: badges, table meta, captions, helper text |

Headings get their size and tracking from the `@layer base` rules in
`global.css` — do not re-specify `text-3xl font-semibold` on an `h1` unless
overriding.

### Micro-label system (arbitrary px sizes)

An intentional tier below `text-xs` for dense data UI. Use these exact sizes;
do not invent new arbitrary values.

| Class | Role | Conventions |
|-------|------|-------------|
| `text-[11px]` | Field labels ("Target", "Acquirer"), eval-table headers, micro chips (`Badge` `chip` variant) | Usually `font-semibold uppercase tracking-wide text-muted-foreground` |
| `text-[10px]` | Smallest tier: BETA pill, reader-toolbar labels, mono file-format chips, tiny count pills | Same uppercase treatment, or `font-mono font-normal` for format chips |
| `text-[13px]` | Taxonomy L1 mono IDs — a deliberate per-level step (L1 `13px` → L2/L3 `11px`) — and code: `CodeBlock` and the Bulk data command rows | `font-mono text-foreground/80` for IDs; `font-mono text-foreground` for code |
| `text-[9px]` | `.tooltip-help-trigger-compact` glyph only | Defined in `global.css`, not used inline |

Rule of thumb: `text-xs` is the floor for readable sentences; the px tiers are
for labels, chips, and IDs where density matters more than reading comfort.

Eyebrows (uppercase labels above titles, stats and control groups) use the
`Eyebrow` component (`components/ui/eyebrow.tsx`, or `eyebrowClassName` on
elements you can't wrap): `text-xs font-medium uppercase tracking-wider
text-muted-foreground`. One size, one tracking. Don't hand-roll
`tracking-[...]` values.

Page titles come from `PageHeader` (through `PageShell`): the h1 uses
`clamp(1.75rem, 1.25rem + 1.6vw, 2.5rem)` so it never wraps at desktop width.

Write page names, menu links, headings and labels in sentence case, for
example "Bulk data" and "Sources & methods". Proper names and the titles of
legal documents ("Privacy Policy") keep their capitals. In menus the legal
links use sentence case too. When you relabel an internal menu link, keep its old name in
`trackedName`, so analytics records one name for it.

## Color

### Semantic tokens

All colors are HSL CSS variables in `client/global.css` (`:root` for light,
`.dark` for dark; dark mode is class-based, toggled from the nav). Tailwind
maps them in `tailwind.config.ts`. Use the semantic classes — never raw hexes
or `hsl(...)` literals in components.

| Token | Role |
|-------|------|
| `background` / `foreground` | Surfaces and primary text |
| `cream` | App/page background (`body` uses `bg-cream`) — warm white in light mode and charcoal in dark mode |
| `card`, `popover` | Elevated surfaces |
| `primary` | Navy in light mode and pale blue in dark mode for actions, active nav, links and tinted counts (`bg-primary/10 text-primary`) |
| `vermilion` | Primary dataset count, selected data markers and section marks in the margin |
| `secondary` | Soft fills; `secondary-foreground` also powers `.prose-copy` body-copy color |
| `muted` / `muted-foreground` | Subdued fills and secondary text |
| `accent` | Hover fills (`hover:bg-accent/60`) |
| `destructive` | Errors, destructive actions |
| `border` / `input` / `ring` | Separators (`border-border`, subtle: `border-border/50`), form borders, focus rings |

Opacity modifiers stay on the small approved set already in use (`/5`, `/10`,
`/20`, `/25`, `/30`, `/40`, `/50`, `/60`, `/70`, `/80`, `/95`); text emphasis
steps use `/80`.

### Status tokens

Status color always goes through a semantic token, never Tailwind
`emerald-*`/`amber-*`/`red-*`/`blue-*` classes. Each token passes WCAG AA as
text on `card` in both themes, and pairs with its `-foreground` for solid fills.
Soft fills use the `/5`, `/10`, `/15`, `/20` opacity steps.

| Token | Meaning | Text | Soft fill | Solid |
|-------|---------|------|-----------|-------|
| `success` | Verified, passed, complete | `text-success` | `bg-success/10` | `bg-success text-success-foreground` |
| `warning` | Caution, unverified, markup highlight | `text-warning` | `bg-warning/10` | `bg-warning text-warning-foreground` |
| `info` | Neutral notice | `text-info` | `bg-info/10` | `bg-info text-info-foreground` |
| `destructive` | Errors, destructive actions | `text-destructive` | `bg-destructive/10` | `bg-destructive text-destructive-foreground` |

- Dark `--destructive` is a lighter red (5.6:1 as text on card) and its
  `-foreground` is near-black (5.6:1), the same way dark `--primary` works. No
  `dark:text-red-400` overrides: the bare token is correct in both themes.
- Use the Badge (`success`/`warning`/`info`/`danger`) and Alert
  (`destructive`/`success`/`warning`/`info`) variants before hand-rolling.
- Categorical palettes are not status: the favorites tag color picker
  (`favorites/TagPill.tsx`) keeps its Tailwind hues on purpose.
- Error dialogs (`ErrorModal`): red on the icon only; the Close button is
  `variant="outline"`.

### Radius

Use `rounded-sm` (4px) for small details, `rounded-md` (7px) for compact
items, and `rounded-lg` (9px) for buttons, inputs, and menus. Cards and
panels use `rounded-xl` (15px). Charts and dialogs use `rounded-2xl` (20px).
Reserve `--radius-feature` (18–26px) for the large split and navy panels.
`rounded-full` is for pills, avatars, dots and icon-only circular controls —
never for text buttons. Buttons use the `rounded-lg` default; don't override
it per page.

### Charts

All chart colors import from `client/lib/chart-palette.ts` — no chart component
declares its own. The module has three groups:

1. **Categorical series** (`CHART_SERIES_COLORS`, `CHART_SERIES_PALETTE`,
   `INDUSTRY_CHART_PALETTE`): `hsl(var(--chart-1..8))`, defined in
   `global.css` with dark variants (Tailwind: `bg-chart-1`...). Max 8 series
   (`CHART_MAX_CATEGORICAL_SERIES`); fold the tail into an "Other" series
   colored `--chart-neutral` instead of cycling hues.
   Every light-mode series color, `--chart-neutral` included, keeps at least
   3:1 contrast against `--card` and `--background` (WCAG non-text
   contrast); change `critical.css` in step with `global.css`.
   Stacked bars and areas draw a `hsl(var(--card))` 1px stroke so touching
   segments never depend on their contrast with each other.
   Heatmap cells (`heatmapCellFill`) use `--heatmap`, not `--chart-1`: its
   dark value stays darker so foreground text keeps 4.5:1 at every opacity.
2. **Semantic assignments** (`OWNERSHIP_SERIES_COLORS`, `DEAL_TYPE_COLORS`,
   `PROCESSING_STATUS_COLORS`, `SECTOR_CONCENTRATION_LINE_COLOR`,
   `CHART_NEUTRAL_SERIES_COLOR` for unknown/other).
3. **Structural strokes** (grid, guides, reference lines, marker chips):
   `hsl(var(--token) / alpha)` strings that follow theme changes automatically.

## Badges and pills

`client/components/ui/badge.tsx` renders a `span` (valid inside buttons,
headings, prose) and exports `Badge` plus `badgeVariants` for interactive
elements that need pill styling on a `button` or `a`.

| Variant | Look | Use for |
|---------|------|---------|
| `default` | Solid primary | Primary emphasis (taxonomy level chips override its bg) |
| `vermilion` | Primary dataset count and selected data markers |
| `secondary` | Soft secondary fill | Generic counts/labels ("3 sections") |
| `destructive` | Solid destructive | Error states |
| `outline` | Bordered, foreground text | Years, deal metadata on cards/tables |
| `success` / `warning` / `info` / `danger` | Status-token tint + ring | Status chips (verified, unverified, notice, failed) |
| `metadata` | On-background + `ring-border`, muted text | Neutral metadata pills (clause type, year in modal) |
| `muted` | `bg-muted`, muted text | Soft info pills (article/section titles, enum values) |
| `chip` | Bordered `bg-muted/40`, 11px | Micro-label chips (eval labels, doc/pipeline tags); add `font-mono font-normal text-[10px]` for file-format chips |
| `count` | `bg-primary/10 text-primary` | Primary-tinted count pills (taxonomy group/type counts) |

Interactive pills stay real `button`/`a` elements and compose
`cn(badgeVariants({ variant }), ...)` — see the verified/clause-type triggers
in `search/SearchResultsTable.tsx` and the anchor chips in `sources-methods/PipelineSection.tsx`.

Deliberately **not** badges: the footer beta notice, the SEC-filing link pill, filter remove-pills, chart-legend pills
(`Leaderboards`, `TrendsAnalyses`), segmented controls, step-number circles,
and status dots.

## Page frame

Use `PageShell` for standard pages. The navigation, footer, homepage,
reader and page shells share `app-frame` in `global.css`. The frame is at
most 1370px wide with 6.15vw gutters (30–92px). Below 701px, the gutters
are 5.3vw (18–34px). Search uses `app-frame-bleed` for the query bar and
insets its filter rail by 0.75rem. Navigation stays fixed to
the same frame across routes. Keep each layout on a single reading measure.

| `layout` | Content width | Use for |
|----------|---------------|---------|
| `docs` | 720px with an optional sticky 240px contents column on the left (lg+) | About, Sources & methods and XML schema use contents. Legal pages keep a single column. |
| `data` | The full frame | Tables, charts, dashboards and operating costs |
| `settings` | `max-w-4xl` | Account |
| `form` | `max-w-md`, left-aligned under the h1 | Sign in, sign up, password reset, consent |

Use `PageHeader` once at the top of the page. For split pages it belongs
in the first column. For other pages, pass `title`, `description` and any
`actions` to `PageShell`. Use a single divider before sign-in and consent
forms. Keep the controls and any warnings visible together.

On phones, keep the main action and the data it affects together. Let a
wide table scroll inside its own region. Check at 320px and 390px before
and after data loads. Reserve the same space for a chart, its loading
state and its error message so controls below it stay in place.

### Section margins

In section search, keep every caption and excerpt on the same left edge,
including expanded matches. Use a shared 4.5rem margin for article and
section numbers (`Art. I`, `§1.01`). Leave it empty for unnumbered results.
The reader keeps article headings whole and uses the margin for sections.
In narrow columns, put the number above the caption. Keep the original heading for accessible
names and copying. Use a short vermilion rule for the current match and
the same warm `search-hit` highlight in previews and agreement text.
While the Find panel is open, show only its highlights. After it closes, its terms
win where the two overlap.

Find opens in a panel under the reader's header and leaves the header as it
is, so the back link never reads as a way out of Find. Give each term its own
row and make the selected row the search field. Label **Add term** and
**Close** in words. Jump to a match without smooth scrolling, and keep it clear
of the panel. `clearTop` in `lib/scroll.ts` holds that rule for every scroll in
the reader.

Closing Find keeps its terms highlighted, and **Clear** removes them all. List up to
three terms, then "+N", at the end of the section path's line, or above the pins when
they share the header with Contents. The name edits a term without moving the page,
and the × removes it. On a phone, show the colors under the Find icon. Links, defined terms, and folded sections work
again as soon as the panel closes.

A deal detail that has a stored source is a `SourcedValue`: a dotted underline that
opens the source on hover, tap, or Enter. A value without one stays plain text. Show
the recorded words without adding quotation marks, because some are shortened.

## Elevation and motion

Depth comes from one scale shared with the docs in `branding/surfaces.css`.
Use `surface-mist` on grouped summaries and side panels. Keep reading text
and dense lists flat. Use `chart-panel` on a chart and its loading state to
keep both aligned with the page. The same scale supplies Tailwind shadows. Never use `shadow-sm/md/lg/xl`; the design-system spec fails
on them, and on any bordered, rounded `bg-card` surface with no shadow.

| Class | Use for |
|-------|---------|
| `shadow-raised` | Resting surfaces: cards, panels, result rows, chips, outline and primary buttons. `Card` has it built in. |
| `shadow-lifted` | Large feature panels, hovered or selected surfaces, and `Card variant="elevated"`. |
| `shadow-overlay` | Popovers, menus, selects, tooltips, dialogs, sheets, floating cards. |

- A card that is itself one link or button (for example, a dashboard tile) also gets `surface-interactive`: on hover the border picks up
  primary, the shadow lifts and the card rises 1px; it settles on press.
  Motion is skipped under `prefers-reduced-motion`. Cards that only contain
  links or are selectable stay in place. Use a tinted hover on list rows.
- New content fades up with `motion-safe:animate-enter` (220ms): result cards,
  an expanded deal row, a chart. Use it for content that arrives,
  not for every re-render.
- Primary buttons press in (`active:scale-[0.98]`); list-row chevrons nudge
  right on hover (`motion-safe:group-hover:translate-x-0.5`).
- An open table row and its details share a 3px primary rail on the left.

## Links, overlays and copy

- **Reference links.** From a working surface (search, the reader, a terms
  prompt) a link to an in-app reference page (Taxonomy, Sources & methods,
  XML schema, legal pages) uses `ReferenceLink`, which opens a new tab so the
  user keeps their results. `lib/reference-links.spec.ts` enforces this.
  Other sites use `ExternalLink`.
- **Scroll lock.** Radix menus, selects, dialogs and sheets lock page scroll.
  For menus and selects, the `html body[data-scroll-locked]` rule in
  `global.css` keeps the scrollbar and body box unchanged, so nothing shifts
  sideways; dialogs and sheets keep the full lock. Don't remove it;
  `lib/scroll-lock.spec.ts` checks it against the library.
- **Tooltip copy** describes what the control does, in the third person:
  "Opens the Taxonomy page in a new tab", not "open the Taxonomy page".
  Button labels stay imperative ("Open agreement").
- **Company and law firm names** with an intel page are links, drawn by
  `EntityName` (`components/entity/EntityName.tsx`). Their tooltip is the
  owner's wording, an exception to the rule above: "Click to see company intel"
  or "Click to see firm intel". Never nest the link in another link or button.
- **Filter chips** group values of the same filter into one chip with a "+N"
  list (`groupChips` in `SearchActiveFilters.tsx`); the chip's X clears the
  whole filter.
- **Theme toggle** shows a sun or moon for the theme on screen; "System" is a
  menu choice, not the trigger icon.

## Shared primitives

| Component | File | Props |
|-----------|------|-------|
| `PageHeader` | `components/PageHeader.tsx` | `eyebrow?`, `title`, `description?`, `actions?`, `titleId?` |
| `Eyebrow` | `components/ui/eyebrow.tsx` | `asChild?` + HTML attrs; also `eyebrowClassName` |
| `SectionHeader` | `components/SectionHeader.tsx` | `title`, `id`, `description?`, `actions?`, `number?` (opt-in chip; avoid) |
| `SplitIntro` | `components/SplitIntro.tsx` | Two children. Use `standalone` when the introduction fills the page. |
| `ActionLink` | `components/ActionLink.tsx` | `icon`, `title`, `description`, `href`, `onClick?` |
| `ChartPanel` | `components/ChartPanel.tsx` | `title`, `description?`, `controls?`, `children` (chart), `footnote?`, `mobileExpand?` (`true` or a render fn for the modal), `titleAs?`, `id?` |
| `SegmentedControl` | `components/ui/segmented-control.tsx` | `value`, `onValueChange`, `options: {value, label, disabled?}[]`, `aria-label`, `size?: "sm" \| "default"` |
| `Tabs` | `components/ui/tabs.tsx` | Radix tabs with the same pill look as `SegmentedControl`. The list is as wide as its labels; never stretch it across the page (`w-full`, `grid-cols-N`). Both lists scroll sideways and clip anything drawn outside them, so their items use an inset focus ring (`ring-inset`, no ring offset). |
| `ErrorState` | `components/StateMessage.tsx` | `error?` (`{status?, code?, message?}`, `Error`, or string), `title?`, `body?`, `onRetry?`, `action?`, `signInHref?`, `variant?: "card" \| "inline"` |
| `EmptyState` | `components/StateMessage.tsx` | `icon?`, `title`, `body?`, `action?`, `variant?` |
| `describeError` | `components/StateMessage.tsx` | Maps 401/403 → sign in, 404, 429 → slow down, network → retry, 5xx |
| `StatusPage` | `components/StatusPage.tsx` | `code?` or `icon?`, `title`, `description?`, `actions?`, `children?`, `titleAs?`, `role?` |
| `CopyButton` | `components/ui/copy-button.tsx` | `value` (string or fn), `label?` (a11y name), `showLabel?`, `idleText?`, `copiedMessage?`, `failedMessage?`, `onCopied?`, Button props; 32px target |
| `useCopyToClipboard` | `components/ui/copy-button.tsx` | `(resetMs?) => { state, copy(text) }` |
| `CodeBlock` | `components/ui/code-block.tsx` | `code`, `highlighted?` (the same code with colored parts), `label?`, `copyLabel?`, `copyDisabled?`, `onCopied?`, `wrap?` |
| `DocsTableOfContents` | `components/DocsTableOfContents.tsx` | `items: {id, label, level?: 0 \| 1}[]`, `title?`; scroll-spy (`rootMargin: -20% 0px -70% 0px`) and a mobile "On this page" disclosure. Pass it as `PageShell` `toc`. Not the agreement reader's TOC. |
| `ExternalLink` | `components/ui/external-link.tsx` | `href`, `hideIcon?` + anchor attrs; adds the glyph, `target`, `rel`, and an sr-only "(opens in a new tab)" |

Surfaces: `backdrop-blur` is for sticky bars and overlays only, never static
cards. Cards are opaque `bg-card`.
