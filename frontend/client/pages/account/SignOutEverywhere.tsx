import { useState } from "react";
import { Link } from "react-router-dom";
import { FocusableButton } from "@/components/ui/focusable-button";
import { textLinkClass } from "@/components/ui/text-link";
import { toast } from "@/hooks/use-toast";
import { errorMessage } from "@/lib/api/client";
import { signOutEverywhere } from "@/lib/auth-api";

export function SignOutEverywhere({ onSignedOut }: { onSignedOut: () => void }) {
  const [pending, setPending] = useState(false);

  async function submit() {
    setPending(true);
    try {
      await signOutEverywhere();
      toast({ title: "Signed out everywhere" });
      onSignedOut();
    } catch (err) {
      toast({
        title: "Could not sign out",
        description: errorMessage(err, "Please try again."),
        variant: "destructive",
      });
    } finally {
      setPending(false);
    }
  }

  return (
    <section className="border-t border-border pt-6">
      <h2>Sign out everywhere</h2>
      <p className="mt-1 text-sm prose-copy">
        This signs out every browser, including this one, and disconnects your MCP apps. An app in
        use can keep access for a few minutes. API keys still work. Revoke them on your{" "}
        <Link to="/account" className={textLinkClass}>
          account page
        </Link>
        . If someone else knows your password,{" "}
        <Link to="/reset-password" className={textLinkClass}>
          reset it
        </Link>{" "}
        instead.
      </p>
      <FocusableButton
        type="button"
        variant="outline"
        className="mt-4"
        inactive={pending}
        onClick={() => void submit()}
      >
        {pending ? "Signing out…" : "Sign out everywhere"}
      </FocusableButton>
    </section>
  );
}
