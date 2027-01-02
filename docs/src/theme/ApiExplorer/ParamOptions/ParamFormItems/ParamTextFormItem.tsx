import React, { useEffect, useState } from "react";

import FormTextInput from "@theme/ApiExplorer/FormTextInput";
import { Param, setParam } from "@theme/ApiExplorer/ParamOptions/slice";
import { useTypedDispatch } from "@theme/ApiItem/hooks";

export interface ParamProps {
  param: Param;
}

/**
 * A request cannot go out without its required values, so the form starts with their
 * examples. `backend/tests/test_reference_requests.py` sends the same values.
 */
function prefilledValue(param: Param): string {
  const example = param.example ?? param.schema?.example;
  return param.required && example !== undefined ? String(example) : "";
}

export default function ParamTextFormItem({ param }: ParamProps) {
  const dispatch = useTypedDispatch();
  const prefilled = prefilledValue(param);
  const [text, setText] = useState(prefilled);

  useEffect(() => {
    if (prefilled) {
      setText(prefilled);
      dispatch(setParam({ ...param, value: prefilled }));
    }
    // `param` is a new object after each change of its value.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dispatch, prefilled]);

  return (
    <FormTextInput
      isRequired={param.required}
      paramName={param.name}
      placeholder={param.description || param.name}
      value={text}
      onChange={(e: React.ChangeEvent<HTMLInputElement>) => {
        setText(e.target.value);
        dispatch(
          setParam({
            ...param,
            value:
              param.in === "path" || param.in === "query"
                ? e.target.value.replace(/\s/g, "%20")
                : e.target.value,
          })
        );
      }}
    />
  );
}
