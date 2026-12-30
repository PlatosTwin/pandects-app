import { useQuery } from "@tanstack/react-query";
import { ServedHtml } from "@/components/ServedHtml";
import { aboutHtml, type AgreementPageData } from "@/lib/agreement-page";
import { apiGet } from "@/lib/api/client";
import { keys } from "@/lib/query-keys";
import { servedPage } from "@/lib/served-page";

/** Deal details, counsel and related agreements after the text. The page has none until they load. */
export function AboutAgreement({ agreementUuid }: { agreementUuid: string }) {
  const served = servedPage(`/agreements/${agreementUuid}`)?.about;
  const { data } = useQuery({
    queryKey: keys.agreement.page(agreementUuid),
    queryFn: ({ signal }) =>
      apiGet<AgreementPageData>(`v1/agreement-pages/${encodeURIComponent(agreementUuid)}`, undefined, { signal }),
    enabled: !served,
    staleTime: Infinity,
  });
  const html = served ?? (data && aboutHtml(data));
  return html ? <ServedHtml html={html} /> : null;
}
