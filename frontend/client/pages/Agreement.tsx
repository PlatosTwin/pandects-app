import { Link, useParams, useSearchParams } from "react-router-dom";
import { AgreementReader } from "@/components/AgreementReader";
import { ErrorState } from "@/components/StateMessage";
import { Button } from "@/components/ui/button";

/** The form of a section id. The API refuses any other. */
const SECTION_ID_RE = /^(?:[\da-f]{16}|[\da-f]{8}(?:-[\da-f]{4}){3}-[\da-f]{12})$/i;

/**
 * `/agreements/:agreementUuid?focusSectionUuid=&from=` — see
 * `lib/agreement-links.ts` for the query contract and `buildAgreementHref`.
 */
export default function AgreementPage() {
  // The API answers an id in any case. Everything it returns has it in lowercase.
  const agreementUuid = useParams<{ agreementUuid: string }>().agreementUuid?.toLowerCase();
  const [searchParams] = useSearchParams();
  const backTo = searchParams.get("from");
  const requestedFocus = searchParams.get("focusSectionUuid")?.trim();
  const focusDamaged = !!requestedFocus && !SECTION_ID_RE.test(requestedFocus);

  if (!agreementUuid) {
    return (
      <div className="mx-auto max-w-2xl px-4 py-10 sm:px-6 lg:px-8">
        <ErrorState
          error={{ status: 404 }}
          title="Agreement not found"
          body="This link is missing the agreement id."
          action={
            <Button asChild variant="outline" size="sm">
              <Link to="/search">Go to Search</Link>
            </Button>
          }
        />
      </div>
    );
  }

  return (
    <AgreementReader
      // Remount per agreement so per-document state (find, matches, scroll
      // position bookkeeping) never leaks between agreements.
      key={agreementUuid}
      agreementUuid={agreementUuid}
      focusSectionUuid={focusDamaged ? null : requestedFocus}
      focusDamaged={focusDamaged}
      backTo={backTo}
    />
  );
}
