import { useEffect } from "react";

/** Title of a page whose name comes with its data. */
export function usePageTitle(title: string | null | undefined): void {
  useEffect(() => {
    if (!title) return;
    // AppLayout sets the route's own title in its effect, which runs after
    // this one when the data was already cached.
    const timer = setTimeout(() => {
      document.title = title;
    });
    return () => clearTimeout(timer);
  }, [title]);
}
