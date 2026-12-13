import { describe, expect, it } from "vitest";

import { buildVerticalYearCoordinatesGenerator } from "./year-axis";

type GeneratorProps = Parameters<
  ReturnType<typeof buildVerticalYearCoordinatesGenerator>
>[0];

// Recharts 3 passes the axis scale as an object with a map() method,
// not as a callable d3 scale. The grid lines vanish if this breaks.
function propsWithScale(map: (value: unknown) => number | undefined) {
  return {
    xAxis: { scale: { map } },
    width: 500,
    height: 300,
    offset: {},
  } as unknown as GeneratorProps;
}

describe("buildVerticalYearCoordinatesGenerator", () => {
  it("maps years to x coordinates through the recharts scale", () => {
    const generator = buildVerticalYearCoordinatesGenerator([2000, 2010]);
    const props = propsWithScale((value) => (Number(value) - 2000) * 10);

    expect(generator(props, false)).toEqual([0, 100]);
  });

  it("drops years that fall outside the scale domain", () => {
    const generator = buildVerticalYearCoordinatesGenerator([1990, 2005]);
    const props = propsWithScale((value) =>
      Number(value) < 2000 ? undefined : 50,
    );

    expect(generator(props, false)).toEqual([50]);
  });

  it("returns no lines when the axis has no scale yet", () => {
    const generator = buildVerticalYearCoordinatesGenerator([2000]);
    const props = { xAxis: undefined } as unknown as GeneratorProps;

    expect(generator(props, false)).toEqual([]);
  });
});
