import { Check, Link2, X } from "lucide-react";
import { Button, type ButtonProps } from "@/components/ui/button";
import { useCopyToClipboard } from "@/components/ui/copy-button";
import { cn } from "@/lib/utils";

interface CopyLinkButtonProps {
  path: () => string;
  label: string;
  iconOnly?: boolean;
  disabled?: boolean;
  variant?: ButtonProps["variant"];
  className?: string;
}

export function CopyLinkButton({
  path, label, iconOnly, disabled, variant = "ghost", className,
}: CopyLinkButtonProps) {
  const { state, copy } = useCopyToClipboard();
  const message = state === "copied" ? "Link copied" : state === "failed" ? "Copy failed" : "";
  return (
    <>
      <Button
        type="button"
        variant={variant}
        size={iconOnly ? "icon" : "sm"}
        className={cn("shrink-0 gap-1.5 text-muted-foreground hover:text-foreground", className)}
        aria-label={label}
        title={message || label}
        disabled={disabled}
        onClick={() => void copy(window.location.origin + path())}
      >
        {state === "copied" ? (
          <Check className="text-success" aria-hidden="true" />
        ) : state === "failed" ? (
          <X className="text-destructive" aria-hidden="true" />
        ) : (
          <Link2 aria-hidden="true" />
        )}
        {!iconOnly && <span className="hidden lg:inline">{label}</span>}
      </Button>
      <span className="sr-only" role="status">{message}</span>
    </>
  );
}
