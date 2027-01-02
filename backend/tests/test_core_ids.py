import unittest

from backend.core.ids import LOWER_UUID_RE, SECTION_ID_RE, UUID_RE

_LOWER = "0f8fad5b-d9cb-469f-a165-70867728950e"
_UPPER = _LOWER.upper()
_HEX16 = "1a7aeab47932d0d4"


class CoreIdPatternTests(unittest.TestCase):
    def test_uuid_re_accepts_either_case(self) -> None:
        self.assertTrue(UUID_RE.match(_LOWER))
        self.assertTrue(UUID_RE.match(_UPPER))
        self.assertFalse(UUID_RE.match(_HEX16))
        self.assertFalse(UUID_RE.match(_LOWER + "0"))

    def test_lower_uuid_re_rejects_uppercase(self) -> None:
        self.assertTrue(LOWER_UUID_RE.match(_LOWER))
        self.assertFalse(LOWER_UUID_RE.match(_UPPER))

    def test_section_id_re_accepts_hex16_or_uuid(self) -> None:
        for value in (_HEX16, _HEX16.upper(), _LOWER, _UPPER):
            self.assertTrue(SECTION_ID_RE.match(value), value)
        for value in ("", _HEX16[:-1], _HEX16 + "0", "zz7aeab47932d0d4"):
            self.assertFalse(SECTION_ID_RE.match(value), value)


if __name__ == "__main__":
    unittest.main()
