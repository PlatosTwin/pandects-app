import { Fragment } from "react";
import { useLocation } from "react-router-dom";
import { NavItemLink } from "@/components/NavLinkParts";
import { linkKey, trackedName, type NavGroup } from "@/components/navigation-links";
import { trackEvent } from "@/lib/analytics";
import { cn } from "@/lib/utils";
import type { MenuProps } from "./DeferredMenu";
import { useFocusAfterVisit } from "./use-focus-after-visit";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";

export default function NavigationGroup({
  group,
  trigger,
  open,
  onOpenChange,
}: MenuProps & { group: NavGroup }) {
  const { pathname } = useLocation();
  const focusAfterVisit = useFocusAfterVisit();
  return (
    <DropdownMenu modal={false} open={open} onOpenChange={onOpenChange}>
      <DropdownMenuTrigger asChild>{trigger}</DropdownMenuTrigger>
      <DropdownMenuContent align="start" className="w-52 rounded-lg" {...focusAfterVisit}>
        {group.links.map((link) => {
          const active = link.kind === "internal" && pathname === link.to;
          return (
            <Fragment key={linkKey(link)}>
              <DropdownMenuItem asChild>
                <NavItemLink
                  link={link}
                  active={active}
                  onClick={() => trackEvent("nav_data_click", {
                    nav_item: trackedName(link),
                    from_path: pathname,
                    to_path: linkKey(link),
                  })}
                  className={cn(
                    "min-h-9 cursor-pointer items-center gap-2 px-3",
                    active ? "bg-primary/10 font-medium text-primary" : "text-foreground",
                  )}
                />
              </DropdownMenuItem>
              {link.dividerAfter && <DropdownMenuSeparator className="mx-2 my-1.5 bg-border" />}
            </Fragment>
          );
        })}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
