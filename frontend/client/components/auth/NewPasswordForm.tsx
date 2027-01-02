import { FormEvent, useId, useRef, useState } from "react";
import { FocusableButton } from "@/components/ui/focusable-button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";

/** New password with a second entry. Calls `onSubmit` only when both match. */
export function NewPasswordForm({
  onSubmit,
  submitLabel,
  submitting,
  disabled = false,
}: {
  onSubmit: (password: string) => void;
  submitLabel: string;
  submitting: boolean;
  disabled?: boolean;
}) {
  const id = useId();
  const confirmRef = useRef<HTMLInputElement>(null);
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [mismatch, setMismatch] = useState(false);

  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const matches = password === confirmPassword;
    setMismatch(!matches);
    if (matches) onSubmit(password);
    else confirmRef.current?.focus();
  };

  return (
    <form className="grid gap-5" onSubmit={submit}>
      <div className="grid gap-2">
        <Label htmlFor={`${id}-new`} className="text-sm/5 font-medium text-foreground/90">
          New password
        </Label>
        <Input
          id={`${id}-new`}
          type="password"
          autoComplete="new-password"
          minLength={8}
          maxLength={128}
          aria-describedby={`${id}-help`}
          value={password}
          onChange={(event) => setPassword(event.target.value)}
          disabled={disabled}
          required
          className="h-11 bg-card"
        />
        <p id={`${id}-help`} className="text-sm text-muted-foreground">
          Use 8 to 128 characters.
        </p>
      </div>
      <div className="grid gap-2">
        <Label htmlFor={`${id}-confirm`} className="text-sm/5 font-medium text-foreground/90">
          Confirm password
        </Label>
        <Input
          ref={confirmRef}
          id={`${id}-confirm`}
          type="password"
          autoComplete="new-password"
          aria-invalid={mismatch || undefined}
          aria-describedby={mismatch ? `${id}-mismatch` : undefined}
          value={confirmPassword}
          onChange={(event) => setConfirmPassword(event.target.value)}
          disabled={disabled}
          required
          className="h-11 bg-card"
        />
        {mismatch ? (
          <p id={`${id}-mismatch`} role="alert" className="text-sm text-destructive">
            Passwords do not match.
          </p>
        ) : null}
      </div>
      <div className="pt-1">
        <FocusableButton
          type="submit"
          disabled={disabled}
          inactive={submitting}
          className="min-w-40 px-6"
        >
          {submitLabel}
        </FocusableButton>
      </div>
    </form>
  );
}
