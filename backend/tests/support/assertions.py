"""Assertions on API responses."""

import unittest
from typing import cast

from werkzeug.test import TestResponse


def assert_error(
    case: unittest.TestCase, response: TestResponse, status: int, code: str
) -> dict[str, object]:
    """Check an error response: the status, the {"error", "message"} envelope and its code.

    ``code`` is the machine code clients branch on (see backend/core/errors.py).
    Returns the body for further checks.
    """
    case.assertEqual(response.status_code, status, response.get_data(as_text=True))
    body = cast(object, response.get_json(silent=True))
    case.assertIsInstance(body, dict, response.get_data(as_text=True))
    envelope = cast(dict[str, object], body)
    case.assertEqual(envelope.get("error"), code, envelope)
    message = envelope.get("message")
    case.assertIsInstance(message, str, envelope)
    case.assertTrue(cast(str, message).strip(), envelope)
    return envelope
