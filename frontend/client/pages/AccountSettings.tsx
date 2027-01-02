import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { Checkbox } from "@/components/ui/checkbox";
import { decorateReadingText } from "@/components/reader/reading-text";
import { readReadingOptions, writeReadingOptions, type ReadingOptions } from "@/components/reader/reader-preferences";
import { useAuth } from "@/hooks/use-auth";
import { AccountShell } from "./account/AccountShell";
import { DeleteAccountCard, DeleteAccountDialog } from "./account/DeleteAccount";
import { ProfileCard } from "./account/ProfileCard";
import { SignOutEverywhere } from "./account/SignOutEverywhere";

const sample = "The buyer shall pay the fee (including accrued interest) within two days.";
const modes = [
  ["normal", "Normal"],
  ["fade", "Fade text"],
  ["accent", "Accent background"],
] as const;

function ReadingPreferences() {
  const [options, setOptions] = useState(readReadingOptions);
  function update(change: Partial<ReadingOptions>) {
    const next = { ...options, ...change };
    setOptions(next);
    writeReadingOptions(next);
  }

  return (
    <section className="space-y-5 border-t border-border pt-6">
      <div>
        <h2>Agreement reader</h2>
        <p className="mt-1 text-sm text-muted-foreground">These preferences apply in this browser.</p>
      </div>
      <fieldset className="text-sm">
        <legend className="mb-2 font-medium">Parentheticals</legend>
        <div className="flex flex-wrap gap-x-6 gap-y-2">
          {modes.map(([mode, label]) => (
            <label key={mode} className="flex cursor-pointer items-center gap-2">
              <input type="radio" name="parentheticals" className="size-4 accent-primary"
                checked={options.parentheticals === mode} onChange={() => update({ parentheticals: mode })} />
              {label}
            </label>
          ))}
        </div>
      </fieldset>
      <label className="flex cursor-pointer items-center gap-2 text-sm">
        <Checkbox checked={options.largePeriods} onCheckedChange={value => update({ largePeriods: value === true })} />
        Accent periods
      </label>
      <p className="border-l-2 border-border pl-4 leading-relaxed">
        {decorateReadingText(sample, sample, options)}
      </p>
    </section>
  );
}

export default function AccountSettings() {
  const { user } = useAuth();
  return <Settings key={user?.id} />;
}

function Settings() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const [deletePending, setDeletePending] = useState(false);
  const [deleteDialogOpen, setDeleteDialogOpen] = useState(false);
  const [deleteConfirmText, setDeleteConfirmText] = useState("");
  if (!user) return null;

  return (
    <AccountShell title="Settings">
      <div className="grid min-w-0 grid-cols-1 gap-8">
        <ProfileCard user={user} logout={logout} />
        <ReadingPreferences />
        <SignOutEverywhere onSignedOut={() => logout("session-ended")} />
        <DeleteAccountCard
          deletePending={deletePending}
          setDeleteConfirmText={setDeleteConfirmText}
          setDeleteDialogOpen={setDeleteDialogOpen}
        />
        <DeleteAccountDialog
          deleteDialogOpen={deleteDialogOpen}
          setDeleteDialogOpen={setDeleteDialogOpen}
          deleteConfirmText={deleteConfirmText}
          setDeleteConfirmText={setDeleteConfirmText}
          deletePending={deletePending}
          setDeletePending={setDeletePending}
          logout={() => logout("session-ended")}
          navigate={navigate}
        />
      </div>
    </AccountShell>
  );
}
