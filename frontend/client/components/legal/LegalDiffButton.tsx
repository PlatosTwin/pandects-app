import { lazy, Suspense, useState } from "react";

import { Button } from "@/components/ui/button";
import type { LegalChange } from "@/lib/legal-history";

const LegalDiffDialog = lazy(() => import("@/components/legal/LegalDiffDialog"));

/** Opens the word-by-word comparison. Shows nothing when there is no earlier text. */
export function LegalDiffButton({
  change,
  variant = "link",
}: {
  change: LegalChange;
  variant?: "link" | "outline";
}) {
  const [open, setOpen] = useState(false);
  const { previous } = change;
  if (!previous) return null;
  return (
    <>
      <Button
        type="button"
        variant={variant}
        size={variant === "outline" ? "sm" : undefined}
        className={variant === "link" ? "h-auto p-0 text-sm underline underline-offset-4" : undefined}
        aria-haspopup="dialog"
        onClick={() => setOpen(true)}
      >
        See every edit{" "}
        <span className="sr-only">to the {change.title}</span>
      </Button>
      {open ? (
        <Suspense fallback={null}>
          <LegalDiffDialog change={{ ...change, previous }} onClose={() => setOpen(false)} />
        </Suspense>
      ) : null}
    </>
  );
}
