import { lazy } from "react";
import { createPath, Link, useLocation } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { trackEvent } from "@/lib/analytics";
import { AvatarInitial, useNavAuth } from "@/components/NavLinkParts";
import { DeferredMenu } from "@/components/navigation/DeferredMenu";

const AccountDropdown = lazy(() => import("./AccountDropdown"));

export function AuthMenu() {
  const { user, logout } = useNavAuth();
  const location = useLocation();

  // /account resolves the session too, so the public link is safe to use
  // while the first session check is in flight. ProtectedRoute reads `next`.
  if (!user || !logout) {
    return (
      <Button
        asChild
        variant="ghost"
        className="h-9 border border-border bg-transparent px-3 text-sm text-muted-foreground hover:bg-muted/50 hover:text-foreground"
      >
        <Link
          to="/account"
          state={{ next: createPath(location) }}
          onClick={() => {
            trackEvent("nav_signin_click", { from_path: location.pathname, to_path: "/account" });
            trackEvent("auth_open", { from_path: location.pathname, kind: "link" });
          }}
        >
          Sign in
        </Link>
      </Button>
    );
  }

  return (
    <DeferredMenu
      trigger={
        <Button
          variant="ghost"
          size="icon"
          className="h-9 w-9 rounded-full"
          aria-label={`Account menu for ${user.email}`}
          title={user.email}
        >
          <AvatarInitial email={user.email} />
        </Button>
      }
    >
      {(props) => <AccountDropdown {...props} email={user.email} logout={logout} />}
    </DeferredMenu>
  );
}
