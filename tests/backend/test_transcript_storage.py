from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from backend.storage import db


class TranscriptStorageTests(unittest.TestCase):
    def test_existing_database_payload_survives_normal_operations(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(db, "DB_PATH", Path(directory) / "fixture.sqlite"),
        ):
            db.init_db()
            profile = db.ensure_default_profile()
            transcript = db.create_transcript(
                profile,
                "Synthetic note",
                "Synthetic text",
                timeline=[{"text": "Synthetic text", "start": 0, "end": 1}],
            )
            with sqlite3.connect(db.DB_PATH) as conn:
                # Simulate an existing optional column without migrating or erasing its payload.
                conn.execute("ALTER TABLE transcripts ADD COLUMN role_keywords_json TEXT")
                conn.execute(
                    "UPDATE transcripts SET role_keywords_json = ?",
                    ('{"synthetic": ["retained"]}',),
                )
            db.init_db()
            db.update_transcript(transcript["id"], name="Renamed")
            self.assertEqual(db.get_transcript(transcript["id"])["content"], "Synthetic text")
            self.assertNotIn("role_keywords", db.get_transcript(transcript["id"]))
            self.assertEqual(len(db.list_transcripts(profile)), 1)
            with sqlite3.connect(db.DB_PATH) as conn:
                self.assertEqual(
                    conn.execute("SELECT role_keywords_json FROM transcripts").fetchone()[0],
                    '{"synthetic": ["retained"]}',
                )
