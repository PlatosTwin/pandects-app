import { Fragment } from "react";

/** Prefer breaks between ID components without inserting spaces into copied text. */
export function wrapTaxonomyId(id: string) {
  return id.split(/([._])/).map((part, index) => (
    <Fragment key={index}>
      {part}
      {(part === "." || part === "_") && <wbr />}
    </Fragment>
  ));
}
