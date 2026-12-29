import type { ReactElement } from "react";

import ExampleAgreement from "@/components/landing/ExampleAgreement";
import About from "@/pages/About";
import AgreementIndex from "@/pages/AgreementIndex";
import BulkData from "@/pages/BulkData";
import DataLicense from "@/pages/DataLicense";
import Feedback from "@/pages/Feedback";
import { LandingPage } from "@/pages/Landing";
import Leaderboards from "@/pages/Leaderboards";
import License from "@/pages/License";
import PrivacyPolicy from "@/pages/PrivacyPolicy";
import Search from "@/pages/Search";
import SoftwareLicense from "@/pages/SoftwareLicense";
import SourcesMethods from "@/pages/SourcesMethods";
import Support from "@/pages/Support";
import Taxonomy from "@/pages/Taxonomy";
import Terms from "@/pages/Terms";
import TrendsAnalyses from "@/pages/TrendsAnalyses";
import XmlSchema from "@/pages/XmlSchema";

/** The page each prerendered route renders, keyed by its manifest pathname. */
export const PRERENDER_COMPONENTS: Record<string, ReactElement> = {
  "/": <LandingPage example={<ExampleAgreement />} />,
  "/about": <About />,
  "/agreement-index": <AgreementIndex />,
  "/bulk-data": <BulkData />,
  "/feedback": <Feedback />,
  "/leaderboards": <Leaderboards />,
  "/license": <License />,
  "/license/data": <DataLicense />,
  "/license/software": <SoftwareLicense />,
  "/privacy-policy": <PrivacyPolicy />,
  "/search": <Search />,
  "/sources-methods": <SourcesMethods />,
  "/support": <Support />,
  "/taxonomy": <Taxonomy />,
  "/terms": <Terms />,
  "/trends-analyses": <TrendsAnalyses />,
  "/xml-schema": <XmlSchema />,
};
