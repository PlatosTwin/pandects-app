// The places that hold typed text. AuthProvider is above the editors, so it asks here.
const holders = new Set<() => boolean>();

/** `holds` says whether some of the text is not saved yet. Returns the removal. */
export function watchUnsavedText(holds: () => boolean): () => void {
  holders.add(holds);
  return () => { holders.delete(holds); };
}

export const hasUnsavedText = () => [...holders].some((holds) => holds());
