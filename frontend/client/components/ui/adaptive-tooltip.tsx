import type { ReactNode, ComponentProps } from "react";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { useMediaQuery } from "@/hooks/use-media-query";

interface AdaptiveTooltipProps {
  trigger: ReactNode;
  content: ReactNode;
  tooltipProps?: ComponentProps<typeof TooltipContent>;
  popoverProps?: ComponentProps<typeof PopoverContent>;
  /**
   * Force a specific mode instead of auto-detecting.
   * Useful when you want consistent behavior regardless of device.
   */
  forceMode?: "tooltip" | "popover";
  /**
   * Delay duration for tooltip (only applies to Tooltip, not Popover).
   * Passed to the tooltip root; each Tooltip carries its own provider.
   */
  delayDuration?: number;
}

/**
 * AdaptiveTooltip automatically switches between Tooltip (for precise pointers)
 * and Popover (for coarse pointers like touch) based on device capabilities.
 * This provides better UX across different input methods.
 */
export function AdaptiveTooltip({
  trigger,
  content,
  tooltipProps,
  popoverProps,
  forceMode,
  delayDuration,
}: AdaptiveTooltipProps) {
  const isCoarsePointer = useMediaQuery("(pointer: coarse)");

  const usePopover = forceMode === "popover" || (!forceMode && isCoarsePointer);

  if (usePopover) {
    return (
      <Popover>
        <PopoverTrigger asChild>{trigger}</PopoverTrigger>
        {/* Radix popovers render role="dialog", which axe requires to be
            named; callers can override via popoverProps["aria-label"]. */}
        <PopoverContent aria-label="More information" {...popoverProps}>
          {content}
        </PopoverContent>
      </Popover>
    );
  }

  return (
    <Tooltip {...(delayDuration !== undefined ? { delayDuration } : {})}>
      <TooltipTrigger asChild>{trigger}</TooltipTrigger>
      <TooltipContent {...tooltipProps}>{content}</TooltipContent>
    </Tooltip>
  );
}
