/**
 * Locks the static markup of the Sources & Methods page, including each
 * tooltip's trigger, content and props, so refactors of the tooltip sites
 * and links cannot change what the page shows.
 */
import type { ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";

vi.mock("@/components/ui/adaptive-tooltip", () => ({
  AdaptiveTooltip: (props: {
    trigger: ReactNode;
    content: ReactNode;
    tooltipProps?: unknown;
    popoverProps?: unknown;
    delayDuration?: number;
  }) => (
    <span
      data-mock="adaptive-tooltip"
      data-tooltip-props={JSON.stringify(props.tooltipProps)}
      data-popover-props={JSON.stringify(props.popoverProps)}
      data-delay={String(props.delayDuration)}
    >
      {props.trigger}
      <span data-mock="tooltip-content">{props.content}</span>
    </span>
  ),
}));

import SourcesMethods from "./SourcesMethods";

describe("SourcesMethods markup", () => {
  it("renders the same static markup", () => {
    const html = renderToStaticMarkup(
      <MemoryRouter initialEntries={["/sources-methods"]}>
        <SourcesMethods />
      </MemoryRouter>,
    );
    // One tag per line keeps the snapshot small and its diffs readable.
    expect(html.replace(/></g, ">\n<")).toMatchSnapshot();
  });
});
