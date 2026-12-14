import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { PageShell } from "@/components/PageShell";
import { useAuth } from "@/hooks/use-auth";
import { Card } from "@/components/ui/card";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { toast } from "@/hooks/use-toast";
import {
  createApiKey,
  fetchUsage,
  listApiKeys,
  permanentlyDeleteApiKey,
  revokeApiKey,
} from "@/lib/auth-api";
import type { ApiKeySummary, UsageByDay, UsagePeriod } from "@/lib/auth-types";
import { trackEvent } from "@/lib/analytics";
import {
  AUTH_WAKEUP_MESSAGE,
  isAuthWakeupError,
  prewarmAuthBackend,
  withAuthWakeRetry,
} from "@/lib/auth-wake";
import {
  CreateApiKeyDialog,
  PermanentDeleteApiKeyDialog,
  RevealedApiKeyDialog,
  RevokeApiKeyDialog,
} from "./account/ApiKeyDialogs";
import { ApiKeysCard } from "./account/ApiKeysCard";
import { DeleteAccountCard, DeleteAccountDialog } from "./account/DeleteAccount";
import { McpCard } from "./account/McpCard";
import { ProfileCard } from "./account/ProfileCard";
import { UsageCard } from "./account/UsageCard";
import {
  parseIsoDayToUtcMs,
  USAGE_DAY_MS,
  USAGE_RANGE_WINDOW_DAYS,
  utcDayToIso,
  type UsageChartPoint,
} from "./account/usage-chart";

export default function Account() {
  const { status, user, logout, wakePending } = useAuth();
  const navigate = useNavigate();
  const [apiKeysPending, setApiKeysPending] = useState(false);
  const [deletePending, setDeletePending] = useState(false);
  const accountForegroundRefreshInFlightRef = useRef(false);
  const accountForegroundRefreshAtMsRef = useRef(0);

  const [apiKeys, setApiKeys] = useState<ApiKeySummary[]>([]);
  const [usageByDay, setUsageByDay] = useState<UsageByDay[]>([]);
  const [usageTotal, setUsageTotal] = useState(0);
  const [usagePeriod, setUsagePeriod] = useState<UsagePeriod>("1m");
  const [usageKeyFilter, setUsageKeyFilter] = useState("all");
  const usagePeriodRef = useRef<UsagePeriod>("1m");
  const usageKeyFilterRef = useRef("all");
  const usageRequestRunRef = useRef(0);
  const [accountDataLoading, setAccountDataLoading] = useState(false);
  const [accountDataLoaded, setAccountDataLoaded] = useState(false);
  const [accountDataError, setAccountDataError] = useState<string | null>(null);
  const [authWakePending, setAuthWakePending] = useState(false);

  const [newKeyName, setNewKeyName] = useState("");
  const [revealedKey, setRevealedKey] = useState<string | null>(null);

  const [deleteDialogOpen, setDeleteDialogOpen] = useState(false);
  const [deleteConfirmText, setDeleteConfirmText] = useState("");
  const [revokeDialogOpen, setRevokeDialogOpen] = useState(false);
  const [revokeTargetKey, setRevokeTargetKey] = useState<ApiKeySummary | null>(null);
  const [permanentDeleteDialogOpen, setPermanentDeleteDialogOpen] = useState(false);
  const [permanentDeleteTargetKey, setPermanentDeleteTargetKey] =
    useState<ApiKeySummary | null>(null);
  const [createKeyDialogOpen, setCreateKeyDialogOpen] = useState(false);

  const hasAnyKey = apiKeys.some((k) => !k.revoked_at);

  const fetchUsageForSelection = useCallback(
    (period: UsagePeriod, keyId: string) =>
      fetchUsage({
        period,
        apiKeyId: keyId === "all" ? undefined : keyId,
      }),
    [],
  );

  const loadUsageData = useCallback(
    async ({ period, keyId }: { period: UsagePeriod; keyId: string }) => {
      const runId = ++usageRequestRunRef.current;
      const usage = await withAuthWakeRetry(async () => {
        try {
          return await fetchUsageForSelection(period, keyId);
        } catch (error) {
          if (isAuthWakeupError(error)) {
            setAuthWakePending(true);
          }
          throw error;
        }
      });
      if (usageRequestRunRef.current !== runId) return;
      setUsageByDay(usage.by_day);
      setUsageTotal(usage.total);
      setAuthWakePending(false);
    },
    [fetchUsageForSelection],
  );

  const loadAccountData = useCallback(async ({ silent = false }: { silent?: boolean } = {}) => {
    if (!silent) setAccountDataLoading(true);
    setAuthWakePending(false);
    try {
      const keys = await withAuthWakeRetry(async () => {
        try {
          return await listApiKeys();
        } catch (error) {
          if (isAuthWakeupError(error)) {
            setAuthWakePending(true);
          }
          throw error;
        }
      });
      setApiKeys(keys.keys);
      const selectedKeyExists =
        usageKeyFilterRef.current === "all"
          || keys.keys.some((key) => key.id === usageKeyFilterRef.current);
      const usageKey = selectedKeyExists ? usageKeyFilterRef.current : "all";
      if (usageKey !== usageKeyFilterRef.current) {
        usageKeyFilterRef.current = usageKey;
        setUsageKeyFilter(usageKey);
      }
      await loadUsageData({
        period: usagePeriodRef.current,
        keyId: usageKey,
      });
      setAccountDataLoaded(true);
      setAccountDataError(null);
      setAuthWakePending(false);
    } catch (err) {
      setAuthWakePending(false);
      setAccountDataError(err instanceof Error ? err.message : String(err));
      throw err;
    } finally {
      if (!silent) setAccountDataLoading(false);
    }
  }, [loadUsageData]);

  useEffect(() => {
    usagePeriodRef.current = usagePeriod;
  }, [usagePeriod]);

  useEffect(() => {
    usageKeyFilterRef.current = usageKeyFilter;
  }, [usageKeyFilter]);

  useEffect(() => {
    void prewarmAuthBackend();
  }, []);

  useEffect(() => {
    if (!user) {
      setApiKeys([]);
      setUsageByDay([]);
      setUsageTotal(0);
      setUsagePeriod("1m");
      setUsageKeyFilter("all");
      usagePeriodRef.current = "1m";
      usageKeyFilterRef.current = "all";
      setAccountDataLoaded(false);
      setAccountDataLoading(false);
      setAccountDataError(null);
      setAuthWakePending(false);
      return;
    }
    void loadAccountData().catch((err) => {
      if (isAuthWakeupError(err)) return;
      toast({ title: "Failed to load account", description: String(err) });
    });
  }, [loadAccountData, user]);

  useEffect(() => {
    if (!user) return;

    const refreshAccountDataIfVisible = () => {
      if (document.visibilityState !== "visible") return;
      if (accountForegroundRefreshInFlightRef.current) return;
      const now = Date.now();
      if (now - accountForegroundRefreshAtMsRef.current < 1200) return;
      accountForegroundRefreshInFlightRef.current = true;
      accountForegroundRefreshAtMsRef.current = now;
      void loadAccountData({ silent: true })
        .catch(() => undefined)
        .finally(() => {
          accountForegroundRefreshInFlightRef.current = false;
        });
    };

    const onFocus = () => refreshAccountDataIfVisible();
    const onVisibilityChange = () => refreshAccountDataIfVisible();

    window.addEventListener("focus", onFocus);
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => {
      window.removeEventListener("focus", onFocus);
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, [loadAccountData, user]);

  const redactedReminder = useMemo(() => {
    if (status !== "authenticated") return null;
    if (hasAnyKey) return null;
    return "Create an API key to use the API programmatically.";
  }, [status, hasAnyKey]);

  const accountDataBootstrapping = !!user && !accountDataLoaded && !accountDataError;
  const accountWakeLoading = authWakePending && !accountDataLoaded && !accountDataError;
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
  const usageChartData = useMemo<UsageChartPoint[]>(() => {
    const byDayMap = new Map(usageByDay.map((row) => [row.day, Math.max(0, Number(row.count))]));
    const todayIso = new Date().toISOString().slice(0, 10);
    const todayMs = parseIsoDayToUtcMs(todayIso);

    const sortedDays = [...new Set(usageByDay.map((row) => row.day))].sort();
    if (usagePeriod === "all" && sortedDays.length === 0) return [];

    let startMs: number;
    let endMs = todayMs;
    if (usagePeriod === "all") {
      startMs = parseIsoDayToUtcMs(sortedDays[0]);
      endMs = parseIsoDayToUtcMs(sortedDays[sortedDays.length - 1]);
    } else {
      startMs = todayMs - (USAGE_RANGE_WINDOW_DAYS[usagePeriod] - 1) * USAGE_DAY_MS;
    }

    if (endMs < startMs) return [];

    const points: UsageChartPoint[] = [];
    let cumulative = 0;
    for (let dayMs = startMs; dayMs <= endMs; dayMs += USAGE_DAY_MS) {
      const day = utcDayToIso(dayMs);
      const count = byDayMap.get(day) ?? 0;
      cumulative += count;
      points.push({ day, count, cumulative });
    }
    return points;
  }, [usageByDay, usagePeriod]);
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
      await loadAccountData();
      setRevokeDialogOpen(false);
      setRevokeTargetKey(null);
      toast({ title: "API key revoked" });
    } catch (err) {
      toast({
        title: "Failed to revoke key",
        description: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setApiKeysPending(false);
    }
  }, [loadAccountData, revokeTargetKey]);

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
      await loadAccountData();
      setPermanentDeleteDialogOpen(false);
      setPermanentDeleteTargetKey(null);
      toast({ title: "API key deleted" });
    } catch (err) {
      toast({
        title: "Failed to delete API key",
        description: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setApiKeysPending(false);
    }
  }, [loadAccountData, permanentDeleteTargetKey]);

  const submitNewApiKey = useCallback(async () => {
    trackEvent("api_key_new_click", { from_path: "/account" });
    setApiKeysPending(true);
    try {
      const label = newKeyName.trim() || undefined;
      const created = await createApiKey(label);
      setCreateKeyDialogOpen(false);
      setNewKeyName("");
      setRevealedKey(created.api_key_plaintext);
      await loadAccountData();
    } catch (err) {
      toast({
        title: "Failed to create API key",
        description: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setApiKeysPending(false);
    }
  }, [loadAccountData, newKeyName]);

  return (
    <PageShell
      title="Account"
      description={
        status === "anonymous" ? (
          <span className="text-sm prose-copy">
            Sign in to unlock full access, manage API keys, and view API usage.
          </span>
        ) : undefined
      }
      layout="settings"
    >
      {status === "loading" ? (
        <Card className="p-6" role="status" aria-live="polite">
          {wakePending ? AUTH_WAKEUP_MESSAGE : "Loading…"}
        </Card>
      ) : (
        <div className="grid gap-6">
          {user ? (
            <ProfileCard user={user} logout={logout} />
          ) : null}

          {redactedReminder ? (
            <Alert>
              <AlertTitle as="h2">API access</AlertTitle>
              <AlertDescription className="prose-copy">{redactedReminder}</AlertDescription>
            </Alert>
          ) : null}

          <ApiKeysCard
            apiKeysPending={apiKeysPending}
            setApiKeysPending={setApiKeysPending}
            loadAccountData={loadAccountData}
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
            usagePeriodRef={usagePeriodRef}
            usageKeyFilter={usageKeyFilter}
            setUsageKeyFilter={setUsageKeyFilter}
            usageKeyFilterRef={usageKeyFilterRef}
            loadUsageData={loadUsageData}
            usageTotal={usageTotal}
            selectedUsageKeyLabel={selectedUsageKeyLabel}
            usageKeyOptions={usageKeyOptions}
            usageChartData={usageChartData}
            usageXAxisIncludesYear={usageXAxisIncludesYear}
            accountDataBootstrapping={accountDataBootstrapping}
            accountWakeLoading={accountWakeLoading}
          />

          <DeleteAccountCard
            deletePending={deletePending}
            setDeleteConfirmText={setDeleteConfirmText}
            setDeleteDialogOpen={setDeleteDialogOpen}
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

      <DeleteAccountDialog
        deleteDialogOpen={deleteDialogOpen}
        setDeleteDialogOpen={setDeleteDialogOpen}
        deleteConfirmText={deleteConfirmText}
        setDeleteConfirmText={setDeleteConfirmText}
        deletePending={deletePending}
        setDeletePending={setDeletePending}
        logout={logout}
        navigate={navigate}
      />
    </PageShell>
  );
}
