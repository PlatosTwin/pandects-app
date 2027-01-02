import type { ComponentProps } from "react";
import { AdaptiveTooltip } from "@/components/ui/adaptive-tooltip";

type HelpTooltipProps = Omit<ComponentProps<typeof AdaptiveTooltip>, "trigger"> & {
  /** Accessible name of the "?" button. */
  label: string;
  triggerClassName?: string;
};

/** A "?" button that shows help in a tooltip, or in a popover on touch screens. */
export function HelpTooltip({
  label,
  triggerClassName = "tooltip-help-trigger-compact",
  ...tooltip
}: HelpTooltipProps) {
  return (
    <AdaptiveTooltip
      trigger={
        <button type="button" aria-label={label} className={triggerClassName}>
          ?
        </button>
      }
      {...tooltip}
    />
  );
}
