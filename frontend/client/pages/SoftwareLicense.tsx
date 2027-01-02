import { LegalMarkdownPage } from "@/components/LegalMarkdownPage";
import markdown from "../../../LICENSE.md?raw";

function normalizeGplHtml(html: string): string {
  return html.replace(
    /(<h3 id="[^"]+">)(\d+\.\s+[^<.]+)(<\/h3>)/g,
    (_match, open: string, title: string, close: string) => `${open}${title}.${close}`,
  );
}

export default function SoftwareLicense() {
  return (
    <LegalMarkdownPage
      title="GPLv3 Software License"
      markdown={markdown}
      transformHtml={normalizeGplHtml}
      relatedLinks={[
        { to: "/license", label: "License overview" },
        { to: "/license/data", label: "ODbL data license" },
        { to: "/terms", label: "Terms of Service" },
        { to: "/privacy-policy", label: "Privacy Policy" },
      ]}
    />
  );
}
