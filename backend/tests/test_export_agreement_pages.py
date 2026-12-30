"""The files that the web server image holds for the agreement pages."""

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.scripts import export_agreement_pages as export
from backend.tests.support.main_dataset import MainRoutesTestCase


class ExportAgreementPagesTests(MainRoutesTestCase):
    def test_writes_the_answers_of_the_api_without_section_ids(self) -> None:
        client = self.app.test_client()
        with tempfile.TemporaryDirectory() as name, patch.object(export, "_apps", [self.app]):
            folder = Path(name)
            uuids = export.write_lists(self.app, folder)
            for uuid in uuids:
                export.write_page(folder, uuid)
            files = {path.stem: json.loads(path.read_text("utf-8")) for path in folder.iterdir()}
        self.assertEqual(len(uuids), 3)
        self.assertEqual(files.pop("years"), client.get("/v1/agreement-pages").get_json())
        for name, data in files.items():
            if name.startswith("year-"):
                self.assertEqual(data, client.get(f"/v1/agreement-pages?year={name[5:]}").get_json())
                continue
            answer = client.get(f"/v1/agreement-pages/{name}").get_json()
            self.assertEqual({**data, "outline": None}, {**answer, "outline": None})
            self.assertEqual([a["title"] for a in data["outline"]], [a["title"] for a in answer["outline"]])
            self.assertNotIn("section_uuid", json.dumps(data["outline"]))

    def test_refuses_a_database_on_another_computer(self) -> None:
        with patch.dict(os.environ, {"MARIADB_HOST": "pandects-db.internal"}), self.assertRaises(SystemExit):
            export.main(Path("never-made"))
        self.assertFalse(Path("never-made").exists())


if __name__ == "__main__":
    _ = unittest.main()
