import type { Dispatch, SetStateAction } from "react";
import { Button } from "@/components/ui/button";
import { FocusableButton } from "@/components/ui/focusable-button";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { ExternalLink } from "@/components/ui/external-link";
import { textLinkClass } from "@/components/ui/text-link";
import { toast } from "@/hooks/use-toast";
import { errorMessage } from "@/lib/api/client";
import type { ApiKeySummary } from "@/lib/auth-types";
import { Trash2 } from "lucide-react";
import { formatDate } from "@/lib/format-utils";
import { AUTH_WAKEUP_MESSAGE } from "@/lib/auth-wake";
import { DOCS_HOME_URL } from "@/components/navigation-links";

/** Where focus goes when a key dialog closes and its row is gone. */
export const NEW_KEY_BUTTON_ID = "new-api-key";

const API_KEY_DELETE_ICON_BUTTON_CLASS =
  "h-9 w-9 shrink-0 border-destructive/40 text-destructive hover:bg-destructive/10 hover:text-destructive";

const keyLabel = (key: ApiKeySummary) => `${key.name ?? "Untitled key"} (${key.prefix})`;

type ApiKeysCardProps = {
  apiKeysPending: boolean;
  setApiKeysPending: Dispatch<SetStateAction<boolean>>;
  reloadAccountData: () => Promise<void>;
  keysLoaded: boolean;
  accountDataLoading: boolean;
  accountDataBootstrapping: boolean;
  accountWakeLoading: boolean;
  accountDataError: string | null;
  setNewKeyName: Dispatch<SetStateAction<string>>;
  setCreateKeyDialogOpen: Dispatch<SetStateAction<boolean>>;
  activeApiKeys: ApiKeySummary[];
  revokedApiKeys: ApiKeySummary[];
  openRevokeDialog: (key: ApiKeySummary) => void;
  openPermanentDeleteDialog: (key: ApiKeySummary) => void;
};

export function ApiKeysCard({
  apiKeysPending,
  setApiKeysPending,
  reloadAccountData,
  keysLoaded,
  accountDataLoading,
  accountDataBootstrapping,
  accountWakeLoading,
  accountDataError,
  setNewKeyName,
  setCreateKeyDialogOpen,
  activeApiKeys,
  revokedApiKeys,
  openRevokeDialog,
  openPermanentDeleteDialog,
}: ApiKeysCardProps) {
  return (
    <section className="min-w-0 border-t border-border pt-6">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="min-w-0">
          <h2>API keys</h2>
          <p className="mt-1 text-sm prose-copy">
            Use <code className="rounded bg-muted px-1 py-0.5 font-mono text-xs">X-API-Key</code> for API access. Keep keys secret — you can view
            a newly created key only once. Full API examples and reference are on the{" "}
            <ExternalLink href={DOCS_HOME_URL} className={textLinkClass}>
              docs site
            </ExternalLink>
            .
          </p>
        </div>
        <div className="flex w-full flex-col gap-2 sm:w-auto sm:flex-row sm:items-center">
          <FocusableButton
            variant="outline"
            onClick={() => {
              setApiKeysPending(true);
              reloadAccountData()
                .catch((err) => {
                  toast({ title: "Failed to refresh", description: errorMessage(err, "Please try again.") });
                })
                .finally(() => setApiKeysPending(false));
            }}
            inactive={apiKeysPending || accountDataLoading || accountDataBootstrapping}
            className="w-full sm:w-auto"
          >
            Refresh
          </FocusableButton>
          <FocusableButton
            id={NEW_KEY_BUTTON_ID}
            onClick={() => {
              setNewKeyName("");
              setCreateKeyDialogOpen(true);
            }}
            inactive={apiKeysPending || accountDataLoading || accountDataBootstrapping}
            className="w-full sm:w-auto"
          >
            New key
          </FocusableButton>
        </div>
      </div>

      {accountWakeLoading ? (
        <Alert className="mt-4">
          <AlertTitle as="h3">Auth service is waking up</AlertTitle>
          <AlertDescription>{AUTH_WAKEUP_MESSAGE}</AlertDescription>
        </Alert>
      ) : accountDataError ? (
        <Alert className="mt-4" variant="destructive">
          <AlertTitle as="h3">
            {keysLoaded ? "Couldn’t refresh API keys" : "Account data unavailable"}
          </AlertTitle>
          <AlertDescription>
            {accountDataError}{keysLoaded && " Showing the last known key list."}
          </AlertDescription>
        </Alert>
      ) : null}

      {(keysLoaded || accountDataBootstrapping) && <div className="mt-4">
        <div className="grid grid-cols-1 gap-4 wrap-anywhere md:hidden">
          {accountDataBootstrapping || accountWakeLoading ? (
            <div
              role="status"
              aria-live="polite"
              className="border-t border-border py-4 text-sm text-muted-foreground"
            >
              {accountWakeLoading ? AUTH_WAKEUP_MESSAGE : "Loading API keys…"}
            </div>
          ) : (
            <>
              <section className="grid gap-3">
                <h3 className="text-sm font-medium">Active keys</h3>
                {activeApiKeys.length === 0 ? (
                  <div className="border-t border-border py-4 text-sm text-muted-foreground">
                    No active API keys.
                  </div>
                ) : (
                  activeApiKeys.map((k) => (
                    <div
                      key={k.id}
                      className="border-t border-border py-3 tabular-nums"
                    >
                      <div className="text-sm font-medium text-foreground">
                        {k.name ?? "Untitled key"}
                      </div>
                      <div className="mt-0.5 font-mono text-xs text-muted-foreground">
                        {k.prefix}
                      </div>
                      <div className="mt-2 grid gap-1.5 text-xs text-muted-foreground">
                        <div className="flex items-center justify-between gap-3">
                          <span>Created</span>
                          <span className="text-foreground">
                            {formatDate(k.created_at)}
                          </span>
                        </div>
                        <div className="flex items-center justify-between gap-3">
                          <span>Last used</span>
                          <span className="text-foreground">
                            {formatDate(k.last_used_at)}
                          </span>
                        </div>
                      </div>
                      <div className="mt-3 flex gap-2">
                        <Button
                          variant="outline"
                          size="sm"
                          onClick={() => openRevokeDialog(k)}
                          aria-label={`Revoke ${keyLabel(k)}`}
                          disabled={apiKeysPending}
                          className="flex-1"
                        >
                          Revoke
                        </Button>
                        <Button
                          type="button"
                          variant="outline"
                          size="icon"
                          className={API_KEY_DELETE_ICON_BUTTON_CLASS}
                          onClick={() => openPermanentDeleteDialog(k)}
                          disabled={apiKeysPending}
                          title="Delete API key permanently"
                          aria-label={`Delete API key permanently: ${keyLabel(k)}`}
                        >
                          <Trash2 className="h-4 w-4" aria-hidden="true" />
                        </Button>
                      </div>
                    </div>
                  ))
                )}
              </section>
              {revokedApiKeys.length > 0 ? (
                <section className="grid gap-3">
                  <h3 className="text-sm font-medium">Revoked keys</h3>
                  {revokedApiKeys.map((k) => (
                    <div
                      key={k.id}
                      className="border-t border-border py-3 tabular-nums"
                    >
                      <div className="flex items-center gap-2">
                        <div className="text-sm font-medium text-foreground">
                          {k.name ?? "Untitled key"}
                        </div>
                        <span className="shrink-0 rounded border border-border px-1.5 py-0.5 text-xs text-muted-foreground">
                          Revoked
                        </span>
                      </div>
                      <div className="mt-0.5 font-mono text-xs text-muted-foreground">
                        {k.prefix}
                      </div>
                      <div className="mt-2 grid gap-1.5 text-xs text-muted-foreground">
                        <div className="flex items-center justify-between gap-3">
                          <span>Created</span>
                          <span className="text-foreground">
                            {formatDate(k.created_at)}
                          </span>
                        </div>
                        <div className="flex items-center justify-between gap-3">
                          <span>Last used</span>
                          <span className="text-foreground">
                            {formatDate(k.last_used_at)}
                          </span>
                        </div>
                        <div className="flex items-center justify-between gap-3">
                          <span>Revoked</span>
                          <span className="text-foreground">
                            {formatDate(k.revoked_at)}
                          </span>
                        </div>
                      </div>
                      <div className="mt-3 flex justify-end">
                        <Button
                          type="button"
                          variant="outline"
                          size="icon"
                          className={API_KEY_DELETE_ICON_BUTTON_CLASS}
                          onClick={() => openPermanentDeleteDialog(k)}
                          disabled={apiKeysPending}
                          title="Delete API key permanently"
                          aria-label={`Delete API key permanently: ${keyLabel(k)}`}
                        >
                          <Trash2 className="h-4 w-4" aria-hidden="true" />
                        </Button>
                      </div>
                    </div>
                  ))}
                </section>
              ) : null}
            </>
          )}
        </div>
        <div className="hidden grid-cols-1 tabular-nums md:grid md:gap-6">
          <section className="overflow-x-auto">
            <h3 className="mb-2 text-sm font-medium">Active keys</h3>
            <table className="w-full text-sm">
              <caption className="sr-only">Active API keys</caption>
              <thead className="text-xs text-muted-foreground">
                <tr className="border-b">
                  <th scope="col" className="py-2 text-left font-medium">Name</th>
                  <th scope="col" className="py-2 text-left font-medium">Prefix</th>
                  <th scope="col" className="py-2 text-left font-medium">Created</th>
                  <th scope="col" className="py-2 text-left font-medium">Last used</th>
                  <th scope="col" className="py-2 text-right font-medium">Actions</th>
                </tr>
              </thead>
              <tbody>
                {accountDataBootstrapping || accountWakeLoading ? (
                  <tr>
                    <td className="py-3 text-muted-foreground" colSpan={5}>
                      {accountWakeLoading ? AUTH_WAKEUP_MESSAGE : "Loading API keys…"}
                    </td>
                  </tr>
                ) : activeApiKeys.length === 0 ? (
                  <tr>
                    <td className="py-3 text-muted-foreground" colSpan={5}>
                      No active API keys.
                    </td>
                  </tr>
                ) : (
                  activeApiKeys.map((k) => (
                    <tr key={k.id} className="border-b last:border-b-0">
                      <td className="wrap-anywhere py-3 pr-3 font-medium">{k.name ?? "—"}</td>
                      <td className="py-3 pr-3 font-mono text-[13px]">{k.prefix}</td>
                      <td className="py-3 pr-3">{formatDate(k.created_at)}</td>
                      <td className="py-3 pr-3">{formatDate(k.last_used_at)}</td>
                      <td className="py-3 text-right">
                        <div className="flex flex-wrap justify-end gap-2">
                          <Button
                            variant="outline"
                            size="sm"
                            onClick={() => openRevokeDialog(k)}
                            aria-label={`Revoke ${keyLabel(k)}`}
                            disabled={apiKeysPending}
                          >
                            Revoke
                          </Button>
                          <Button
                            type="button"
                            variant="outline"
                            size="icon"
                            className={API_KEY_DELETE_ICON_BUTTON_CLASS}
                            onClick={() => openPermanentDeleteDialog(k)}
                            disabled={apiKeysPending}
                            title="Delete API key permanently"
                            aria-label={`Delete API key permanently: ${keyLabel(k)}`}
                          >
                            <Trash2 className="h-4 w-4" aria-hidden="true" />
                          </Button>
                        </div>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </section>
          {revokedApiKeys.length > 0 ? (
            <section className="overflow-x-auto">
              <h3 className="mb-2 text-sm font-medium">Revoked keys</h3>
              <table className="w-full text-sm">
                <caption className="sr-only">Revoked API keys</caption>
                <thead className="text-xs text-muted-foreground">
                  <tr className="border-b">
                    <th scope="col" className="py-2 text-left font-medium">Name</th>
                    <th scope="col" className="py-2 text-left font-medium">Prefix</th>
                    <th scope="col" className="py-2 text-left font-medium">Created</th>
                    <th scope="col" className="py-2 text-left font-medium">Last used</th>
                    <th scope="col" className="py-2 text-left font-medium">Revoked</th>
                    <th scope="col" className="py-2 text-right font-medium">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {revokedApiKeys.map((k) => (
                    <tr key={k.id} className="border-b last:border-b-0">
                        <td className="wrap-anywhere py-3 pr-3 font-medium">{k.name ?? "—"}</td>
                        <td className="py-3 pr-3 font-mono text-[13px]">{k.prefix}</td>
                        <td className="py-3 pr-3">{formatDate(k.created_at)}</td>
                        <td className="py-3 pr-3">{formatDate(k.last_used_at)}</td>
                        <td className="py-3 pr-3">{formatDate(k.revoked_at)}</td>
                      <td className="py-3 text-right">
                        <Button
                          type="button"
                          variant="outline"
                          size="icon"
                          className={API_KEY_DELETE_ICON_BUTTON_CLASS}
                          onClick={() => openPermanentDeleteDialog(k)}
                          disabled={apiKeysPending}
                          title="Delete API key permanently"
                          aria-label={`Delete API key permanently: ${keyLabel(k)}`}
                        >
                          <Trash2 className="h-4 w-4" aria-hidden="true" />
                        </Button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
          ) : null}
        </div>
      </div>}
    </section>
  );
}
