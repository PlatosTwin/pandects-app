import { LegalMarkdownPage } from "@/components/LegalMarkdownPage";

import markdown from "../legal/odbl-1.0.md?raw";

export default function DataLicense() {
  return (
    <LegalMarkdownPage
      title="ODbL Data License"
      markdown={markdown}
      relatedLinks={[
        { to: "/license", label: "License overview" },
        { to: "/license/software", label: "GPLv3 software license" },
        { to: "/terms", label: "Terms of Service" },
        { to: "/privacy-policy", label: "Privacy Policy" },
      ]}
    />
  );
}
