import { Button } from "@/components/ui/button";
import type { AuthUser } from "@/lib/auth-types";

type ProfileCardProps = {
  user: AuthUser;
  logout: () => void;
};

export function ProfileCard({ user, logout }: ProfileCardProps) {
  return (
    <section className="flex flex-col gap-4 border-t border-border pt-6 sm:flex-row sm:items-center sm:justify-between">
      <div className="min-w-0">
        <h2>Profile</h2>
        <dl className="mt-1 flex gap-2 text-sm">
          <dt className="text-muted-foreground">Email</dt>
          <dd className="wrap-anywhere font-medium text-foreground">{user.email}</dd>
        </dl>
      </div>
      <Button variant="outline" onClick={logout} className="w-full sm:w-auto">
        Sign out
      </Button>
    </section>
  );
}
