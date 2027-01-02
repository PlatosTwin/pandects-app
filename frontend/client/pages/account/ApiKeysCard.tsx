import type { Dispatch, SetStateAction } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { FocusableButton } from "@/components/ui/focusable-button";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { ExternalLink } from "@/components/ui/external-link";
import { textLinkClass } from "@/components/ui/text-link";
import { toast } from "@/hooks/use-toast";
import { errorMessage } from "@/lib/api/client";
import type { ApiKeySummary } from "@/lib/auth-types";
import { Trash2 } from "lucide-react";
import { formatDateTimeValue } from "@/lib/format-utils";
import { AUTH_WAKEUP_MESSAGE } from "@/lib/auth-wake";
import { DOCS_HOME_URL } from "@/components/navigation-links";

/** Where focus goes when a key dialog closes and its row is gone. */
export const NEW_KEY_BUTTON_ID = "new-api-key";

const keyName = (key: ApiKeySummary) => key.name ?? "Untitled key";
const keyLabel = (key: ApiKeySummary) => `${keyName(key)} (${key.prefix})`;

function RevokeKeyButton({
  apiKey,
  disabled,
  onRevoke,
  className,
}: {
  apiKey: ApiKeySummary;
  disabled: boolean;
  onRevoke: (key: ApiKeySummary) => void;
  className?: string;
}) {
  return (
    <Button
      variant="outline"
      size="sm"
      onClick={() => onRevoke(apiKey)}
      aria-label={`Revoke ${keyLabel(apiKey)}`}
      disabled={disabled}
      className={className}
    >
      Revoke
    </Button>
  );
}

function DeleteKeyButton({
  apiKey,
  disabled,
  onDelete,
}: {
  apiKey: ApiKeySummary;
  disabled: boolean;
  onDelete: (key: ApiKeySummary) => void;
}) {
  return (
    <Button
      type="button"
      variant="outline"
      size="icon"
      className="h-9 w-9 shrink-0 border-destructive/40 text-destructive hover:bg-destructive/10 hover:text-destructive"
      onClick={() => onDelete(apiKey)}
      disabled={disabled}
      title="Delete API key permanently"
      aria-label={`Delete API key permanently: ${keyLabel(apiKey)}`}
    >
      <Trash2 className="h-4 w-4" aria-hidden="true" />
    </Button>
  );
}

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
            Use <code>X-API-Key</code> for API access. Keep keys secret — you can view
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
                        {keyName(k)}
                      </div>
                      <div className="mt-0.5 font-mono text-xs text-muted-foreground">
                        {k.prefix}
                      </div>
                      <div className="mt-2 grid gap-1.5 text-xs text-muted-foreground">
                        <div className="flex items-center justify-between gap-3">
                          <span>Created</span>
                          <span className="text-foreground">
                            {formatDateTimeValue(k.created_at)}
                          </span>
                        </div>
                        <div className="flex items-center justify-between gap-3">
                          <span>Last used</span>
                          <span className="text-foreground">
                            {formatDateTimeValue(k.last_used_at)}
                          </span>
                        </div>
                      </div>
                      <div className="mt-3 flex gap-2">
                        <RevokeKeyButton
                          apiKey={k}
                          disabled={apiKeysPending}
                          onRevoke={openRevokeDialog}
                          className="flex-1"
                        />
                        <DeleteKeyButton apiKey={k} disabled={apiKeysPending} onDelete={openPermanentDeleteDialog} />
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
                          {keyName(k)}
                        </div>
                        <Badge variant="metadata" className="shrink-0">Revoked</Badge>
                      </div>
                      <div className="mt-0.5 font-mono text-xs text-muted-foreground">
                        {k.prefix}
                      </div>
                      <div className="mt-2 grid gap-1.5 text-xs text-muted-foreground">
                        <div className="flex items-center justify-between gap-3">
                          <span>Created</span>
                          <span className="text-foreground">
                            {formatDateTimeValue(k.created_at)}
                          </span>
                        </div>
                        <div className="flex items-center justify-between gap-3">
                          <span>Last used</span>
                          <span className="text-foreground">
                            {formatDateTimeValue(k.last_used_at)}
                          </span>
                        </div>
                        <div className="flex items-center justify-between gap-3">
                          <span>Revoked</span>
                          <span className="text-foreground">
                            {formatDateTimeValue(k.revoked_at)}
                          </span>
                        </div>
                      </div>
                      <div className="mt-3 flex justify-end">
                        <DeleteKeyButton apiKey={k} disabled={apiKeysPending} onDelete={openPermanentDeleteDialog} />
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
                      <td className="wrap-anywhere py-3 pr-3 font-medium">{keyName(k)}</td>
                      <td className="py-3 pr-3 font-mono text-[13px]">{k.prefix}</td>
                      <td className="py-3 pr-3">{formatDateTimeValue(k.created_at)}</td>
                      <td className="py-3 pr-3">{formatDateTimeValue(k.last_used_at)}</td>
                      <td className="py-3 text-right">
                        <div className="flex flex-wrap justify-end gap-2">
                          <RevokeKeyButton apiKey={k} disabled={apiKeysPending} onRevoke={openRevokeDialog} />
                          <DeleteKeyButton apiKey={k} disabled={apiKeysPending} onDelete={openPermanentDeleteDialog} />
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
                      <td className="wrap-anywhere py-3 pr-3 font-medium">{keyName(k)}</td>
                      <td className="py-3 pr-3 font-mono text-[13px]">{k.prefix}</td>
                      <td className="py-3 pr-3">{formatDateTimeValue(k.created_at)}</td>
                      <td className="py-3 pr-3">{formatDateTimeValue(k.last_used_at)}</td>
                      <td className="py-3 pr-3">{formatDateTimeValue(k.revoked_at)}</td>
                      <td className="py-3 text-right">
                        <DeleteKeyButton apiKey={k} disabled={apiKeysPending} onDelete={openPermanentDeleteDialog} />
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
