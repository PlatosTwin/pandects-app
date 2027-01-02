import { useCallback, useEffect, useMemo, useState } from "react";
import { AccountShell } from "./account/AccountShell";
import { useAccountData } from "@/hooks/use-account-data";
import { useAuth } from "@/hooks/use-auth";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { toast } from "@/hooks/use-toast";
import { errorMessage, isApiError } from "@/lib/api/client";
import { createApiKey, permanentlyDeleteApiKey, revokeApiKey } from "@/lib/auth-api";
import type { ApiKeySummary, UsagePeriod } from "@/lib/auth-types";
import { trackEvent } from "@/lib/analytics";
import { AUTH_WAKEUP_MESSAGE, prewarmAuthBackend } from "@/lib/auth-wake";
import {
  CreateApiKeyDialog,
  PermanentDeleteApiKeyDialog,
  RevealedApiKeyDialog,
  RevokeApiKeyDialog,
} from "./account/ApiKeyDialogs";
import { ApiKeysCard } from "./account/ApiKeysCard";
import { McpCard } from "./account/McpCard";
import { UsageCard } from "./account/UsageCard";
import { buildUsageChartPoints } from "./account/usage-chart";

export default function Account() {
  const { user } = useAuth();
  // A new (or no) user starts from a clean page: default range, all keys, closed dialogs.
  return <AccountPage key={user?.id ?? "signed-out"} />;
}

function AccountPage() {
  const { status, user, wakePending } = useAuth();
  const [apiKeysPending, setApiKeysPending] = useState(false);

  const [usagePeriod, setUsagePeriod] = useState<UsagePeriod>("1m");
  const [selectedUsageKey, setUsageKeyFilter] = useState("all");
  const account = useAccountData({
    userId: user?.id ?? null,
    period: usagePeriod,
    keyFilter: selectedUsageKey,
  });
  const { apiKeys, usageByDay, usageTotal, usageKeyFilter } = account;
  const accountDataError = account.keysError;
  const accountDataLoading = account.loading;
  const reloadAccountData = account.reload;
  const { invalidate, reloadAfterKeyChange } = account;

  const [newKeyName, setNewKeyName] = useState("");
  const [revealedKey, setRevealedKey] = useState<string | null>(null);

  const [revokeDialogOpen, setRevokeDialogOpen] = useState(false);
  const [revokeTargetKey, setRevokeTargetKey] = useState<ApiKeySummary | null>(null);
  const [permanentDeleteDialogOpen, setPermanentDeleteDialogOpen] = useState(false);
  const [permanentDeleteTargetKey, setPermanentDeleteTargetKey] =
    useState<ApiKeySummary | null>(null);
  const [createKeyDialogOpen, setCreateKeyDialogOpen] = useState(false);

  const hasAnyKey = apiKeys.some((k) => !k.revoked_at);

  useEffect(() => {
    void prewarmAuthBackend();
  }, []);

  const redactedReminder = useMemo(() => {
    if (status !== "authenticated") return null;
    if (!account.keysLoaded || accountDataError || hasAnyKey) return null;
    return "Create an API key to use the API programmatically.";
  }, [status, account.keysLoaded, accountDataError, hasAnyKey]);

  const accountDataBootstrapping = !!user && !account.keysLoaded && !accountDataError;
  const accountWakeLoading = account.wakePending && accountDataBootstrapping;
  const activeApiKeys = useMemo(() => apiKeys.filter((key) => !key.revoked_at), [apiKeys]);
  const revokedApiKeys = useMemo(() => apiKeys.filter((key) => !!key.revoked_at), [apiKeys]);
  const usageKeyOptions = useMemo(() => {
    return [
      { id: "all", label: "All keys" },
      ...apiKeys.map((key) => {
        const keyName = key.name?.trim() ? key.name.trim() : "Untitled key";
        return {
          id: key.id,
          label: key.revoked_at ? `${keyName} (${key.prefix}) [revoked]` : `${keyName} (${key.prefix})`,
        };
      }),
    ];
  }, [apiKeys]);
  const usageChartData = useMemo(
    () => buildUsageChartPoints(usageByDay, usagePeriod, new Date().toISOString().slice(0, 10)),
    [usageByDay, usagePeriod],
  );
  const usageXAxisIncludesYear = usagePeriod === "1y" || usagePeriod === "all";
  const selectedUsageKeyLabel = useMemo(
    () => usageKeyOptions.find((option) => option.id === usageKeyFilter)?.label ?? "All keys",
    [usageKeyFilter, usageKeyOptions],
  );

  const openRevokeDialog = useCallback((key: ApiKeySummary) => {
    setRevokeTargetKey(key);
    setRevokeDialogOpen(true);
  }, []);

  const confirmRevokeKey = useCallback(async () => {
    if (!revokeTargetKey) return;
    setApiKeysPending(true);
    try {
      await revokeApiKey(revokeTargetKey.id);
      await reloadAfterKeyChange();
      setRevokeDialogOpen(false);
      setRevokeTargetKey(null);
      toast({ title: "API key revoked" });
    } catch (err) {
      toast({
        title: "Failed to revoke key",
        description: errorMessage(err, "Please try again."),
      });
    } finally {
      setApiKeysPending(false);
    }
  }, [reloadAfterKeyChange, revokeTargetKey]);

  const openPermanentDeleteDialog = useCallback((key: ApiKeySummary) => {
    setPermanentDeleteTargetKey(key);
    setPermanentDeleteDialogOpen(true);
  }, []);

  const confirmPermanentDeleteKey = useCallback(async () => {
    if (!permanentDeleteTargetKey) return;
    trackEvent("api_key_permanent_delete_click", {
      from_path: "/account",
      was_revoked: Boolean(permanentDeleteTargetKey.revoked_at),
    });
    setApiKeysPending(true);
    try {
      await permanentlyDeleteApiKey(permanentDeleteTargetKey.id);
      await reloadAfterKeyChange();
      setPermanentDeleteDialogOpen(false);
      setPermanentDeleteTargetKey(null);
      toast({ title: "API key deleted" });
    } catch (err) {
      toast({
        title: "Failed to delete API key",
        description: errorMessage(err, "Please try again."),
      });
    } finally {
      setApiKeysPending(false);
    }
  }, [reloadAfterKeyChange, permanentDeleteTargetKey]);

  const submitNewApiKey = useCallback(async () => {
    trackEvent("api_key_new_click", { from_path: "/account" });
    setApiKeysPending(true);
    try {
      const label = newKeyName.trim() || undefined;
      const created = await createApiKey(label);
      setCreateKeyDialogOpen(false);
      setNewKeyName("");
      setRevealedKey(created.api_key_plaintext);
      await reloadAfterKeyChange();
    } catch (err) {
      // The key can exist although its answer was lost. Show it before a second try.
      if (isApiError(err) && err.isNetworkError) void invalidate();
      toast({
        title: "Failed to create API key",
        description: errorMessage(err, "Please try again."),
      });
    } finally {
      setApiKeysPending(false);
    }
  }, [invalidate, reloadAfterKeyChange, newKeyName]);

  return (
    <AccountShell
      title="API & usage"
      description={
        status === "anonymous" ? (
          <span className="text-sm prose-copy">
            Sign in to unlock full access, manage API keys, and view API usage.
          </span>
        ) : undefined
      }
    >
      {status === "loading" ? (
        <div className="border-t border-border py-6 text-sm text-muted-foreground" role="status" aria-live="polite">
          {wakePending ? AUTH_WAKEUP_MESSAGE : "Loading…"}
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-8">
          {redactedReminder ? (
            <Alert>
              <AlertTitle as="h2">API access</AlertTitle>
              <AlertDescription className="prose-copy">{redactedReminder}</AlertDescription>
            </Alert>
          ) : null}

          <ApiKeysCard
            apiKeysPending={apiKeysPending}
            setApiKeysPending={setApiKeysPending}
            reloadAccountData={reloadAccountData}
            keysLoaded={account.keysLoaded}
            accountDataLoading={accountDataLoading}
            accountDataBootstrapping={accountDataBootstrapping}
            accountWakeLoading={accountWakeLoading}
            accountDataError={accountDataError}
            setNewKeyName={setNewKeyName}
            setCreateKeyDialogOpen={setCreateKeyDialogOpen}
            activeApiKeys={activeApiKeys}
            revokedApiKeys={revokedApiKeys}
            openRevokeDialog={openRevokeDialog}
            openPermanentDeleteDialog={openPermanentDeleteDialog}
          />

          <McpCard />

          <UsageCard
            usagePeriod={usagePeriod}
            setUsagePeriod={setUsagePeriod}
            usageKeyFilter={usageKeyFilter}
            setUsageKeyFilter={setUsageKeyFilter}
            usageTotal={account.loaded ? usageTotal : null}
            usageError={account.error}
            onRetry={account.invalidate}
            selectedUsageKeyLabel={selectedUsageKeyLabel}
            usageKeyOptions={usageKeyOptions}
            usageChartData={usageChartData}
            usageXAxisIncludesYear={usageXAxisIncludesYear}
            accountDataBootstrapping={accountDataBootstrapping}
            accountWakeLoading={account.wakePending}
          />
        </div>
      )}

      <CreateApiKeyDialog
        createKeyDialogOpen={createKeyDialogOpen}
        setCreateKeyDialogOpen={setCreateKeyDialogOpen}
        newKeyName={newKeyName}
        setNewKeyName={setNewKeyName}
        submitNewApiKey={submitNewApiKey}
        apiKeysPending={apiKeysPending}
      />

      <RevealedApiKeyDialog revealedKey={revealedKey} setRevealedKey={setRevealedKey} />

      <RevokeApiKeyDialog
        revokeDialogOpen={revokeDialogOpen}
        setRevokeDialogOpen={setRevokeDialogOpen}
        revokeTargetKey={revokeTargetKey}
        setRevokeTargetKey={setRevokeTargetKey}
        confirmRevokeKey={confirmRevokeKey}
        apiKeysPending={apiKeysPending}
      />

      <PermanentDeleteApiKeyDialog
        permanentDeleteDialogOpen={permanentDeleteDialogOpen}
        setPermanentDeleteDialogOpen={setPermanentDeleteDialogOpen}
        permanentDeleteTargetKey={permanentDeleteTargetKey}
        setPermanentDeleteTargetKey={setPermanentDeleteTargetKey}
        confirmPermanentDeleteKey={confirmPermanentDeleteKey}
        apiKeysPending={apiKeysPending}
      />
    </AccountShell>
  );
}
