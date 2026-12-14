import { eyebrowClassName } from "@/components/ui/eyebrow";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import type { AuthUser } from "@/lib/auth-types";

type ProfileCardProps = {
  user: AuthUser;
  logout: () => void;
};

export function ProfileCard({ user, logout }: ProfileCardProps) {
  return (
    <Card className="p-6">
      <h2 className="text-xl font-semibold">Profile</h2>
      <div className="mt-4 flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
        <dl className="grid min-w-0 gap-4 text-sm sm:grid-flow-col sm:gap-10">
          <div className="min-w-0">
            <dt className={eyebrowClassName}>Email</dt>
            <dd className="mt-1 wrap-break-word text-foreground">{user.email}</dd>
          </div>
        </dl>
        <Button variant="outline" onClick={logout} className="w-full sm:w-auto">
          Sign out
        </Button>
      </div>
    </Card>
  );
}
