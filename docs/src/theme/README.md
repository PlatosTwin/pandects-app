# Swizzled theme components

These files override components from two packages. Docusaurus picks the file here instead of the package file with the same path under `@theme/`.

- `docusaurus-theme-openapi-docs` 4.7.1 (the OpenAPI components). Upstream path: `node_modules/docusaurus-theme-openapi-docs/src/theme/<path>`.
- `@docusaurus/theme-classic` 3.10.2 and `@theme-original` wrappers (the Docusaurus layout components).

When you upgrade either package, diff each file against its new upstream version and port the local change.

The files copied from `docusaurus-theme-openapi-docs` keep its MIT license. Its notice is in [`LICENSE-docusaurus-openapi-docs`](LICENSE-docusaurus-openapi-docs).

| File | Source | Local change |
| --- | --- | --- |
| `ApiItem/index.tsx` | openapi theme 4.7.1 | Loads the API explorer lazily. Adds default servers (production and local) when the spec lists none. |
| `ApiItem/ApiExplorerPanel.tsx` | none (new file) | Small wrapper so `ApiItem` can lazy-load `ApiExplorer`. |
| `ApiItem/store.ts` | openapi theme 4.7.1 | None. Identical copy, kept so the local `ApiItem` imports it. |
| `ApiTabs/index.tsx`, `DiscriminatorTabs/index.tsx`, `MimeTabs/index.tsx`, `OperationTabs/index.tsx`, `SchemaTabs/index.tsx` | openapi theme 4.7.1 | Same fix in all five: keep tab refs in `useRef`, wrap the tabs in `TabsProvider` with `useTabsContextValue`, add `type="button"` and an `aria-label` to the scroll arrows, and guard the resize observer. |
| `ApiExplorer/CodeTabs/index.tsx` | openapi theme 4.7.1 | The `TabsProvider` fix above, and tab refs indexed by tab value. |
| `ApiExplorer/buildPostmanRequest.ts`, `ApiExplorer/CodeSnippets/index.tsx` | `@theme-original/ApiExplorer/...` | Leave out the API key header, in the request and in the code example, while the visitor has not typed a key. |
| `ApiExplorer/FormItem/index.tsx` | openapi theme 4.7.1 | Shows a "Pending" badge and uses the schema styles for the label. |
| `ApiExplorer/ParamOptions/index.tsx` | openapi theme 4.7.1 | Marks parameters whose description starts with "Pending:" and passes that to `FormItem`. |
| `ApiExplorer/ParamOptions/ParamFormItems/ParamTextFormItem.tsx` | openapi theme 4.7.1 | Fills in the example of a required parameter, so the form can be sent as it is. The upstream theme fills in only list examples. |
| `ApiExplorer/MethodEndpoint/index.tsx`, `ApiExplorer/Server/index.tsx`, `ApiExplorer/Server/slice.ts` | openapi theme 4.7.1 | Offer the production API and the local API as server options, and pick the local one on localhost. |
| `ApiExplorer/Response/index.tsx` | openapi theme 4.7.1 | Shows the status code with a label, and renders the response panel even when the spec lists no servers. |
| `ParamsItem/index.tsx` | openapi theme 4.7.1 | Descriptions are optional. A leading "Pending:" is removed and the first letter is capitalized. |
| `SchemaItem/index.tsx` | openapi theme 4.7.1 | Inlines `guard`, renders list items as `li`, and drops extra fragments. |
| `DocItem/index.tsx` | `@theme-original/DocItem` | Renders API docs with a static store and a skeleton loader. Other docs use the original component. |
| `NavbarItem/index.js` | `@theme-original/NavbarItem` | Sends the navbar link to the main app's `/search` page to `http://localhost:8080/search` on a local host. |
| `DocSidebar/Desktop/CollapseButton/`, `DocRoot/Layout/Sidebar/ExpandButton/` | `@docusaurus/theme-classic` 3.10.2 | Draw the site's own chevron icon. |
