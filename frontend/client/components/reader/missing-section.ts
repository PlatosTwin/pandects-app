import { toast } from "@/hooks/use-toast";

/** A link, or a saved passage, can outlive the section it names. */
export function sayMissingSection() {
  toast({ title: "This section is no longer in this agreement." });
}
