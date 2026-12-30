import React from "react";

import CodeSnippetsOriginal from "@theme-original/ApiExplorer/CodeSnippets";
import { hasCredentials } from "@theme/ApiExplorer/buildPostmanRequest";
import { useTypedSelector } from "@theme/ApiItem/hooks";

const CodeSnippetsComponent = CodeSnippetsOriginal as React.ComponentType<any>;

// The upstream mask writes a placeholder over every credential, also over one that is
// empty. Without a key there is nothing to hide, and the example must not show a header.
export default function CodeSnippets(props: any) {
  const auth = useTypedSelector((state: any) => state.auth);
  return <CodeSnippetsComponent {...props} maskCredentials={hasCredentials(auth)} />;
}
