import { createRef } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, it } from "vitest";
import { PipelineSection } from "./PipelineSection";

// Models from more than one company made the labels, and each label names its
// own model, so this step must not name one company.
it("credits the taxonomy labels to AI agents in general", () => {
  const ref = createRef<HTMLDivElement>();
  const text = renderToStaticMarkup(
    <PipelineSection
      pipelineRef={ref}
      progressRef={ref}
      firstStepRef={ref}
      lastStepRef={ref}
      pipelineLine={{ top: 0, height: 0 }}
    />,
  );
  expect(text).toContain("AI agents read sections and assign labels");
  expect(text).not.toMatch(/Claude|GPT|OpenAI|Anthropic/i);
});
