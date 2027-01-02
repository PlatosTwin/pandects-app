import unittest

from etl.utils import llm_models


class LlmModelNameTests(unittest.TestCase):
    def test_model_names_are_unchanged(self) -> None:
        # A change here changes what the pipeline sends to billed APIs.
        self.assertEqual(
            {name: getattr(llm_models, name) for name in dir(llm_models) if name.isupper()},
            {
                "XML_VERIFY_MODEL": "gpt-5.4-mini",
                "AI_REPAIR_FIRST_PASS_MODEL": "gpt-5.4-mini",
                "AI_REPAIR_RETRY_MODEL": "gpt-5.4",
                "AI_REPAIR_SOURCE_VERDICT_MODEL": "gpt-5.4",
                "TX_METADATA_OFFLINE_MODEL": "gpt-5.4-mini",
                "TX_METADATA_WEB_SEARCH_FIRST_MODEL": "gpt-5.4-mini",
                "TX_METADATA_WEB_SEARCH_RETRY_MODEL": "gpt-5.4",
                "VOYAGE_EMBED_MODEL": "voyage-4-large",
            },
        )


if __name__ == "__main__":
    _ = unittest.main()
