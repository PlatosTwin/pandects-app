import json
import unittest

from etl.domain.h_taxonomy import parse_taxonomy_llm_response_text, serialize_taxonomy_labels


class ParseTaxonomyLlmResponseTextTests(unittest.TestCase):
    def test_assignments_shape_maps_each_section_to_stripped_categories(self) -> None:
        raw = json.dumps(
            {
                "assignments": [
                    {"section_uuid": "s-1", "categories": [" Indemnification ", "", "   "]},
                    {"section_uuid": "s-2", "categories": []},
                ]
            }
        )
        self.assertEqual(
            parse_taxonomy_llm_response_text(raw),
            {"s-1": ["Indemnification"], "s-2": []},
        )

    def test_mapping_shape_maps_each_key_to_stripped_categories(self) -> None:
        raw = json.dumps({"s-1": ["Termination ", " "], "s-2": ["Closing", "Closing"]})
        self.assertEqual(
            parse_taxonomy_llm_response_text(raw),
            {"s-1": ["Termination"], "s-2": ["Closing", "Closing"]},
        )

    def test_assignments_key_wins_over_the_mapping_shape(self) -> None:
        raw = json.dumps({"assignments": [], "s-1": ["Closing"]})
        self.assertEqual(parse_taxonomy_llm_response_text(raw), {})

    def test_rejects_malformed_responses(self) -> None:
        cases: list[tuple[str, type[Exception], str]] = [
            ("not json", json.JSONDecodeError, ""),
            ("[]", ValueError, "Response JSON is not an object."),
            ('{"assignments": {}}', TypeError, "assignments must be a list."),
            ('{"assignments": ["s-1"]}', TypeError, "assignment items must be objects."),
            (
                '{"assignments": [{"section_uuid": 1, "categories": []}]}',
                TypeError,
                "assignment.section_uuid must be a string.",
            ),
            (
                '{"assignments": [{"section_uuid": "s-1", "categories": "Closing"}]}',
                TypeError,
                "assignment.categories must be an array of strings.",
            ),
            (
                '{"assignments": [{"section_uuid": "s-1", "categories": ["Closing", 2]}]}',
                TypeError,
                "assignment.categories must be an array of strings.",
            ),
            ('{"s-1": "Closing"}', TypeError, "section category values must be arrays of strings."),
            ('{"s-1": [null]}', TypeError, "section category values must be arrays of strings."),
        ]
        for raw, error, message in cases:
            with self.subTest(raw=raw):
                with self.assertRaises(error) as caught:
                    _ = parse_taxonomy_llm_response_text(raw)
                if message:
                    self.assertEqual(str(caught.exception), message)


class SerializeTaxonomyLabelsTests(unittest.TestCase):
    def test_strips_drops_blanks_and_dedupes_in_first_seen_order(self) -> None:
        payload = serialize_taxonomy_labels([" Closing", "Termination", "Closing ", "", "  ", "Indemnification"])
        self.assertEqual(payload, '["Closing", "Termination", "Indemnification"]')

    def test_empty_list_serializes_to_an_empty_json_array(self) -> None:
        self.assertEqual(serialize_taxonomy_labels([]), "[]")

    def test_keeps_non_ascii_characters_unescaped(self) -> None:
        payload = serialize_taxonomy_labels(["Représentations"])
        self.assertEqual(payload, '["Représentations"]')
        self.assertEqual(json.loads(payload), ["Représentations"])


if __name__ == "__main__":
    _ = unittest.main()
