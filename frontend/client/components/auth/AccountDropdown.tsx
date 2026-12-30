import { Link, useLocation } from "react-router-dom";
import type { MenuProps } from "@/components/navigation/DeferredMenu";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { trackEvent } from "@/lib/analytics";
import { useFocusAfterVisit } from "@/components/navigation/use-focus-after-visit";
import { PROJECT_LINKS, trackedName } from "@/components/navigation-links";
import { AvatarInitial } from "@/components/NavLinkParts";

export default function AccountDropdown({
  email,
  logout,
  trigger,
  open,
  onOpenChange,
}: MenuProps & { email: string; logout: () => void }) {
  const location = useLocation();
  const focusAfterVisit = useFocusAfterVisit();
  return (
    <DropdownMenu modal={false} open={open} onOpenChange={onOpenChange}>
      <DropdownMenuTrigger asChild>{trigger}</DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-64" {...focusAfterVisit}>
        <DropdownMenuLabel className="flex items-center gap-3 font-normal">
          <AvatarInitial email={email} />
          <span className="min-w-0 truncate text-sm font-medium text-foreground">
            {email}
          </span>
        </DropdownMenuLabel>
        <DropdownMenuSeparator />
        <DropdownMenuItem asChild>
          <Link to="/account">Account</Link>
        </DropdownMenuItem>
        <DropdownMenuItem asChild>
          <Link to="/favorites">Favorites</Link>
        </DropdownMenuItem>
        <DropdownMenuItem asChild>
          <Link to="/account/excerpts">Saved excerpts</Link>
        </DropdownMenuItem>
        <DropdownMenuItem asChild>
          <Link to="/account/settings">Settings</Link>
        </DropdownMenuItem>
        <DropdownMenuSeparator />
        {PROJECT_LINKS.map((link) => (
          <DropdownMenuItem key={link.to} asChild>
            <Link
              to={link.to}
              onClick={() =>
                trackEvent("nav_secondary_click", {
                  nav_item: trackedName(link),
                  from_path: location.pathname,
                  to_path: link.to,
                })
              }
            >
              {link.label}
            </Link>
          </DropdownMenuItem>
        ))}
        <DropdownMenuSeparator />
        <DropdownMenuItem
          onSelect={() => {
            logout();
            trackEvent("auth_logout", { from_path: location.pathname });
          }}
        >
          Sign out
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
