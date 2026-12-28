export * from "domutils-upstream";

// css-select 4/5 and cheerio-select 2 still expect the guards removed in domutils 4.
export { hasChildren, isCDATA, isComment, isDocument, isTag, isText } from "domhandler";
