import buildPostmanRequestOriginal from "@theme-original/ApiExplorer/buildPostmanRequest";

/** True after the visitor typed a value for the selected security scheme. */
export function hasCredentials(auth: any): boolean {
  const schemes = auth.options[auth.selected] ?? [];
  return schemes.some((scheme: any) =>
    Object.values(auth.data[scheme.key] ?? {}).some(Boolean)
  );
}

/**
 * The API key is optional. For an empty key, the upstream function writes the header
 * `X-API-Key: <X-API-Key>`, in the code example and in the request that it sends.
 */
export default function buildPostmanRequest(postman: any, options: any) {
  const { auth } = options;
  return buildPostmanRequestOriginal(
    postman,
    hasCredentials(auth)
      ? options
      : { ...options, auth: { ...auth, selected: undefined } }
  );
}
