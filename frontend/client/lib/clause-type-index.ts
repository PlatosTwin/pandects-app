import type { ClauseTypeNode, ClauseTypeTree } from "@/lib/clause-types";

export function indexClauseTypePaths(
  tree: ClauseTypeTree,
): Record<string, readonly string[]> {
  const index: Record<string, readonly string[]> = {};

  const isClauseTypeNode = (
    value: ClauseTypeNode | ClauseTypeTree,
  ): value is ClauseTypeNode =>
    Object.prototype.hasOwnProperty.call(value, "id");

  const visit = (node: ClauseTypeTree, ancestors: string[]) => {
    for (const [label, value] of Object.entries(node)) {
      if (typeof value === "string") {
        index[value] = [...ancestors, label];
        continue;
      }
      if (isClauseTypeNode(value)) {
        index[value.id] = [...ancestors, label];
        if (value.children) {
          visit(value.children, [...ancestors, label]);
        }
      } else {
        visit(value, [...ancestors, label]);
      }
    }
  };

  visit(tree, []);
  return index;
}

export function indexClauseTypeLabels(
  tree: ClauseTypeTree,
): Record<string, string> {
  const index: Record<string, string> = {};

  const isClauseTypeNode = (
    value: ClauseTypeNode | ClauseTypeTree,
  ): value is ClauseTypeNode =>
    Object.prototype.hasOwnProperty.call(value, "id");

  const visit = (node: ClauseTypeTree) => {
    for (const [label, value] of Object.entries(node)) {
      if (typeof value === "string") {
        index[value] = label;
        continue;
      }
      if (isClauseTypeNode(value)) {
        index[value.id] = label;
        if (value.children) {
          visit(value.children);
        }
      } else {
        visit(value);
      }
    }
  };

  visit(tree);
  return index;
}

/**
 * Groups with no types below them. No section carries their id, so a filter on one
 * finds nothing. The Taxonomy page still shows them as groups, without a search link.
 * The clause-type picker leaves them out.
 */
export const UNLABELED_GROUP_IDS: ReadonlySet<string> = new Set(["ma.nav.covenants.tax"]);

/** The tree without the given nodes and everything below them. */
export function withoutNodes(tree: ClauseTypeTree, ids: ReadonlySet<string>): ClauseTypeTree {
  const result: ClauseTypeTree = {};
  for (const [label, value] of Object.entries(tree)) {
    const id = typeof value === "string" ? value : value.id;
    if (typeof id === "string" && ids.has(id)) continue;
    result[label] =
      typeof value !== "string" && typeof id === "string" && value.children
        ? { id, children: withoutNodes(value.children as ClauseTypeTree, ids) }
        : value;
  }
  return result;
}

/** `ids` plus every id below them: a filter on a parent also matches its descendants. */
export function withDescendantIds(
  tree: ClauseTypeTree,
  ids: readonly string[],
): string[] {
  const wanted = new Set(ids);
  const result = new Set(ids);

  const visit = (node: ClauseTypeTree, inherited: boolean) => {
    for (const value of Object.values(node)) {
      const id = typeof value === "string" ? value : value.id;
      const isIncluded = inherited || (typeof id === "string" && wanted.has(id));
      if (isIncluded && typeof id === "string") result.add(id);
      if (typeof value === "string") continue;
      const children = typeof id === "string" ? value.children : value;
      if (children) visit(children as ClauseTypeTree, isIncluded);
    }
  };

  visit(tree, false);
  return [...result];
}
