/** The page nginx put in `#served-page`, if this visit started on one. */
const slot = typeof document === "undefined" ? null : document.getElementById("served-page");
const path = slot?.querySelector<HTMLElement>("[data-path]")?.dataset.path;
const page = slot && path ? {
  path,
  html: slot.innerHTML,
  about: slot.querySelector(".agreement-about")?.outerHTML,
} : null;

export function servedPage(pathname: string) {
  return page?.path === pathname ? page : null;
}
