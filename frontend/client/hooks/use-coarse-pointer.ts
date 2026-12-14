import { useMediaQuery } from "@/hooks/use-media-query";

/** True on a device whose main pointer is a finger. */
export function useCoarsePointer(): boolean {
  return useMediaQuery("(pointer: coarse)");
}
