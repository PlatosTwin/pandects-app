// The remarkable package ships no types. This covers only what legal-markdown.ts uses.
declare module "remarkable" {
  export type RemarkableToken = {
    type: string;
    content?: string;
    hLevel?: number;
  };
  export type RemarkableRule = (
    tokens: RemarkableToken[],
    idx: number,
    options?: unknown,
    env?: unknown,
  ) => string;
  export type RemarkablePlugin = (md: Remarkable, options?: unknown) => void;
  export class Remarkable {
    constructor(options?: { html?: boolean; typographer?: boolean });
    use(plugin: RemarkablePlugin, options?: unknown): this;
    render(markdown: string, env?: object): string;
    renderer: { rules: Record<string, RemarkableRule> };
  }
}

declare module "remarkable/linkify" {
  import type { RemarkablePlugin } from "remarkable";
  export const linkify: RemarkablePlugin;
}
