import { readFileSync } from "node:fs";
import ts from "typescript";
import { describe, expect, it } from "vitest";
import {
  ACTION_KIND_LABELS,
  CONSIDERATION_KIND_LABELS,
  ENTITY_ROLE_LABELS,
  ENTITY_TYPE_LABELS,
  STRUCTURE_FEATURE_DEFINITIONS,
  STRUCTURE_FEATURE_LABELS,
  STRUCTURE_TYPE_DEFINITIONS,
  STRUCTURE_TYPE_LABELS,
} from "./transaction-chart";

// The chart is a free-form dict in the OpenAPI spec, so check:api cannot see
// it. This spec reads the backend's validator and response schema as text and
// fails when shared/transaction-chart.ts no longer matches them.
const VALIDATOR = "backend/services/transaction_chart_schema.py";
const RESPONSE_SCHEMA = "backend/schemas/transaction_charts.py";
const TYPES = "frontend/shared/transaction-chart.ts";
const repoFile = (path: string) =>
  readFileSync(new URL(`../../${path}`, import.meta.url), "utf8");

const validatorPy = repoFile(VALIDATOR);
const responsePy = repoFile(RESPONSE_SCHEMA);
const typesTs = ts.createSourceFile(TYPES, repoFile(TYPES), ts.ScriptTarget.Latest);

// Reads `NAME = ("a", "b", ...)` (an annotation is allowed) from Python
// source. It scans to the closing parenthesis outside strings and comments,
// and throws a "could not read" error on anything other than plain string
// literals, commas and comments, so a parse failure is never reported as drift.
function parsePyStringTuple(source: string, name: string, file: string): string[] {
  const head = new RegExp(`^${name}[ \\t]*(?::[^=\\n]*)?=[ \\t]*\\(`, "m").exec(source);
  if (!head) {
    throw new Error(`${name} is missing from ${file}. If it was renamed, update this spec.`);
  }
  const cannotRead = (why: string) =>
    new Error(
      `This test could not read the tuple ${name} in ${file} (${why}). ` +
        "It reads only a tuple of plain string literals; update the parser in this spec.",
    );
  const values: string[] = [];
  let expectValue = true;
  let i = head.index + head[0].length;
  while (i < source.length) {
    const ch = source[i];
    if (ch === ")") return values;
    if (/\s/.test(ch)) {
      i += 1;
    } else if (ch === "#") {
      while (i < source.length && source[i] !== "\n") i += 1;
    } else if (ch === ",") {
      if (expectValue) throw cannotRead("an empty item");
      expectValue = true;
      i += 1;
    } else if (ch === '"' || ch === "'") {
      if (!expectValue) throw cannotRead("two strings with no comma between them");
      if (source.startsWith(ch.repeat(3), i)) throw cannotRead("a triple-quoted string");
      let value = "";
      i += 1;
      while (source[i] !== ch) {
        if (i >= source.length || source[i] === "\n") throw cannotRead("an unterminated string");
        if (source[i] === "\\") throw cannotRead("an escape sequence");
        value += source[i];
        i += 1;
      }
      values.push(value);
      expectValue = false;
      i += 1;
    } else {
      throw cannotRead(`unexpected text ${JSON.stringify(source.slice(i, i + 20))}`);
    }
  }
  throw cannotRead("no closing parenthesis");
}

function parsePyIntConstant(source: string, name: string, file: string): string {
  const match = new RegExp(
    `^${name}[ \\t]*(?::[^=\\n]*)?=[ \\t]*(\\d+)[ \\t]*(?:#.*)?$`,
    "m",
  ).exec(source);
  if (!match) {
    throw new Error(`${name} = <integer> is missing from ${file}. If it was renamed or changed form, update this spec.`);
  }
  return match[1];
}

const pyTuple = (name: string) => parsePyStringTuple(validatorPy, name, VALIDATOR);

function tsDeclaration(name: string): ts.Statement {
  const found = typesTs.statements.find(
    (s) => (ts.isTypeAliasDeclaration(s) || ts.isInterfaceDeclaration(s)) && s.name.text === name,
  );
  if (!found) throw new Error(`${name} is missing from ${TYPES}. If it was renamed, update this spec.`);
  return found;
}

function unionMembers(name: string): string[] {
  const decl = tsDeclaration(name);
  if (!ts.isTypeAliasDeclaration(decl) || !ts.isUnionTypeNode(decl.type)) {
    throw new Error(`${name} in ${TYPES} is not a union of string literals.`);
  }
  return decl.type.types.map((t) => {
    if (!ts.isLiteralTypeNode(t) || !ts.isStringLiteral(t.literal)) {
      throw new Error(`${name} in ${TYPES} has a member that is not a string literal.`);
    }
    return t.literal.text;
  });
}

function propertyNames(members: ts.NodeArray<ts.TypeElement>): string[] {
  return members
    .filter(ts.isPropertySignature)
    .map((m) => (ts.isIdentifier(m.name) || ts.isStringLiteral(m.name) ? m.name.text : "?"));
}

function interfaceMembers(name: string): ts.NodeArray<ts.TypeElement> {
  const decl = tsDeclaration(name);
  if (!ts.isInterfaceDeclaration(decl)) throw new Error(`${name} in ${TYPES} is not an interface.`);
  return decl.members;
}

function propertyType(members: ts.NodeArray<ts.TypeElement>, name: string): ts.TypeNode {
  const prop = members.filter(ts.isPropertySignature).find((m) => ts.isIdentifier(m.name) && m.name.text === name);
  if (!prop?.type) throw new Error(`property ${name} is missing from ${TYPES}.`);
  return prop.type;
}

// An object literal type, or the object member of a `{...} | null` union.
function objectLiteralMembers(node: ts.TypeNode, where: string): ts.NodeArray<ts.TypeElement> {
  if (ts.isTypeLiteralNode(node)) return node.members;
  if (ts.isUnionTypeNode(node)) {
    const literal = node.types.find(ts.isTypeLiteralNode);
    if (literal) return literal.members;
  }
  throw new Error(`${where} in ${TYPES} is not an object type.`);
}

const sorted = (values: Iterable<string>) => [...values].sort();

describe("transaction chart types match the backend", () => {
  const enums: [python: string, typescript: string, labels: Record<string, unknown>[]][] = [
    ["STRUCTURE_TYPES", "StructureType", [STRUCTURE_TYPE_LABELS, STRUCTURE_TYPE_DEFINITIONS]],
    ["FEATURES", "StructureFeature", [STRUCTURE_FEATURE_LABELS, STRUCTURE_FEATURE_DEFINITIONS]],
    ["ENTITY_ROLES", "EntityRole", [ENTITY_ROLE_LABELS]],
    ["ENTITY_TYPES", "EntityType", [ENTITY_TYPE_LABELS]],
    ["ACTION_KINDS", "ActionKind", [ACTION_KIND_LABELS]],
    ["CONSIDERATION_KINDS", "ConsiderationKind", [CONSIDERATION_KIND_LABELS]],
  ];

  it.each(enums)("%s in the validator equals the %s union", (python, typescript) => {
    expect(
      sorted(unionMembers(typescript)),
      `${python} in ${VALIDATOR} and ${typescript} in ${TYPES} differ. Add or remove the value on both sides, with its label.`,
    ).toEqual(sorted(pyTuple(python)));
  });

  it.each(enums)("every %s value has a label", (python, _typescript, labels) => {
    for (const map of labels) {
      expect(sorted(Object.keys(map)), `a label map for ${python} in ${TYPES} is out of date`).toEqual(
        sorted(pyTuple(python)),
      );
    }
  });

  it("schema_version equals the validator's SCHEMA_VERSION", () => {
    const pyVersion = parsePyIntConstant(validatorPy, "SCHEMA_VERSION", VALIDATOR);
    const tsVersion = propertyType(interfaceMembers("TransactionChart"), "schema_version");
    expect(ts.isLiteralTypeNode(tsVersion) && ts.isNumericLiteral(tsVersion.literal)).toBe(true);
    expect(
      (tsVersion as ts.LiteralTypeNode).literal.getText(typesTs),
      `SCHEMA_VERSION in ${VALIDATOR} changed: update TransactionChart.schema_version in ${TYPES} and the layout code`,
    ).toBe(pyVersion);
  });

  it("each chart object's fields equal a key set the validator accepts", () => {
    const names = new Map<string, string>();
    for (const m of validatorPy.matchAll(/^(_[A-Z_]+) = \(([^)]*)\)/gm)) {
      names.set(m[1], m[2]);
    }
    const pySets = [...validatorPy.matchAll(/_unknown_keys\(\s*out,\s*\w+,\s*(?:\{([^}]*)\}|set\((\w+)\))/g)].map(
      (m) => {
        const literal = m[1] ?? names.get(m[2]);
        if (literal === undefined) throw new Error(`${VALIDATOR}: cannot resolve ${m[2]}`);
        return sorted([...literal.matchAll(/"([^"]+)"/g)].map((x) => x[1])).join(", ");
      },
    );
    const chart = interfaceMembers("TransactionChart");
    const tsObjects: Record<string, ts.NodeArray<ts.TypeElement>> = {
      TransactionChart: chart,
      "TransactionChart.provenance": objectLiteralMembers(propertyType(chart, "provenance"), "TransactionChart.provenance"),
      ChartEntity: interfaceMembers("ChartEntity"),
      ChartStep: interfaceMembers("ChartStep"),
      ChartOwnership: interfaceMembers("ChartOwnership"),
      ChartAction: interfaceMembers("ChartAction"),
      ChartEntityChange: interfaceMembers("ChartEntityChange"),
      ChartConsideration: interfaceMembers("ChartConsideration"),
    };
    const tsSets = Object.entries(tsObjects).map(
      ([name, members]) => [name, sorted(propertyNames(members)).join(", ")] as const,
    );
    const unmatchedTs = tsSets.filter(([, fields]) => !pySets.includes(fields));
    const unmatchedPy = pySets.filter((fields) => !tsSets.some(([, f]) => f === fields));
    expect(
      { typescriptWithNoBackendMatch: unmatchedTs, backendWithNoTypescriptMatch: unmatchedPy },
      `The fields of a chart object in ${TYPES} differ from the key sets that ${VALIDATOR} accepts (its _unknown_keys calls). Make the two sides list the same fields.`,
    ).toEqual({ typescriptWithNoBackendMatch: [], backendWithNoTypescriptMatch: [] });
  });

  it("the response fields equal the backend response schema", () => {
    const schemaFields = (className: string) => {
      const body = responsePy.match(new RegExp(`^class ${className}\\(Schema\\):\\n((?:(?: {4}.*)?\\n)*)`, "m"))?.[1];
      if (!body) throw new Error(`${className} is missing from ${RESPONSE_SCHEMA}. If it was renamed, update this spec.`);
      return sorted([...body.matchAll(/^ {4}(\w+) = fields\./gm)].map((m) => m[1]));
    };
    const response = interfaceMembers("TransactionChartResponse");
    expect(
      sorted(propertyNames(response)),
      `TransactionChartResponse in ${TYPES} differs from TransactionChartResponseSchema in ${RESPONSE_SCHEMA}`,
    ).toEqual(schemaFields("TransactionChartResponseSchema"));
    expect(
      sorted(propertyNames(objectLiteralMembers(propertyType(response, "agreement"), "TransactionChartResponse.agreement"))),
      `TransactionChartResponse.agreement in ${TYPES} differs from TransactionChartAgreementSchema in ${RESPONSE_SCHEMA}`,
    ).toEqual(schemaFields("TransactionChartAgreementSchema"));
  });
});

describe("the Python readers in this spec", () => {
  const read = (source: string) => parsePyStringTuple(source, "KINDS", "x.py");

  it("reads a multi-line tuple with a trailing comma", () => {
    expect(read('KINDS: tuple[str, ...] = (\n    "a",\n    "b",\n)\n')).toEqual(["a", "b"]);
  });

  it("ignores comments, including ones with parentheses and quotes", () => {
    const source = 'KINDS = (\n    # first (A)\n    "a",  # a value (A) "quoted"\n    "b",\n)\n';
    expect(read(source)).toEqual(["a", "b"]);
  });

  it("keeps a # or a parenthesis inside a string", () => {
    expect(read("KINDS = (\"a#b\", 'c)d')")).toEqual(["a#b", "c)d"]);
  });

  it("reads single-quoted strings", () => {
    expect(read("KINDS = ('a', 'b')")).toEqual(["a", "b"]);
  });

  it("raises a could-not-read error on input it cannot parse", () => {
    for (const source of [
      'KINDS = ("a", OTHER)',
      'KINDS = ("a" "b")',
      'KINDS = ("a",',
      'KINDS = (f"a",)',
      'KINDS = ("""a""",)',
    ]) {
      expect(() => read(source), source).toThrow(/could not read the tuple KINDS in x\.py/);
    }
  });

  it("raises a not-found error when the name is missing", () => {
    expect(() => read('OTHER = ("a",)')).toThrow(/KINDS is missing from x\.py/);
  });

  it("reads an integer constant with an annotation and a trailing comment", () => {
    expect(parsePyIntConstant("SCHEMA_VERSION = 2\n", "SCHEMA_VERSION", "x.py")).toBe("2");
    expect(parsePyIntConstant("SCHEMA_VERSION: int = 3  # bump with the brief\n", "SCHEMA_VERSION", "x.py")).toBe("3");
    expect(() => parsePyIntConstant("SCHEMA_VERSION = VERSION\n", "SCHEMA_VERSION", "x.py")).toThrow(
      /SCHEMA_VERSION = <integer> is missing from x\.py/,
    );
  });
});
