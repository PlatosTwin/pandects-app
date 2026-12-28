import { ActionLink } from "@/components/ActionLink";
import { GITHUB_URL } from "@/components/navigation-links";
import { PageHeader } from "@/components/PageHeader";
import { SplitIntro } from "@/components/SplitIntro";
import { trackEvent } from "@/lib/analytics";
import { useEffect, useRef } from "react";
import { Bug, GitPullRequest, MessageSquare } from "lucide-react";

const generalFeedbackUrl =
  "https://airtable.com/embed/appsaasOdbK3k0JIR/pagX6sJC7D7wihUto/form";

export default function Feedback() {
  const trackedRef = useRef(false);

  useEffect(() => {
    if (trackedRef.current) return;
    trackedRef.current = true;
    trackEvent("feedback_form_view", { section: "general_feedback" });
  }, []);

  return (
    <SplitIntro standalone>
      <div>
        <PageHeader
          title="Feedback"
          titleId="channels-heading"
          className="mb-0 sm:mb-0"
          description="If you spot an error in the data, include the agreement link and the section or field we should check."
        />
      </div>
      <nav id="channels" className="scroll-mt-24" aria-label="Feedback channels">
        <ActionLink
          icon={MessageSquare}
          title="Send feedback"
          description="Ask a question or suggest a correction"
          href={generalFeedbackUrl}
        />
        <ActionLink
          icon={Bug}
          title="Open an issue"
          description="Report a bug or request a feature on GitHub"
          href={`${GITHUB_URL}/issues`}
        />
        <ActionLink
          icon={GitPullRequest}
          title="Contribute code"
          description="Read the contribution guide on GitHub"
          href={`${GITHUB_URL}/blob/main/CONTRIBUTING.md`}
        />
      </nav>
    </SplitIntro>
  );
}
