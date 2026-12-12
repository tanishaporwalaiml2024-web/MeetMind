"""Unit and API tests for MeetMind NLP engine and FastAPI endpoints."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from app.main import analyze, analyze_meeting, AnalyzeRequest, delete_meeting, dashboard_stats, get_meeting, list_meetings, update_action_item_status, ActionStatusUpdate


class MeetMindNlpTests(unittest.TestCase):
    def test_extracts_decision_and_action(self) -> None:
        text = (
            "The team agreed to use React for the dashboard. "
            "Priya will prepare the UI prototype by Friday. "
            "The timeline is good and the project is progressing."
        )
        result = analyze(text)
        self.assertTrue(result["decisions"])
        self.assertEqual(len(result["action_items"]), 1)
        self.assertEqual(result["action_items"][0]["assignee"], "Priya")
        self.assertEqual(result["action_items"][0]["deadline"], "by Friday")
        self.assertIn(result["sentiment"]["label"], {"Positive", "Neutral", "Negative"})
        person_names = {e["text"] for e in result["entities"] if e["label"] == "PERSON"}
        self.assertIn("Priya", person_names)
        self.assertNotIn("The", person_names)
        self.assertNotIn("Friday", person_names)

    def test_splits_recap_deadlines_and_extracts_speakers(self) -> None:
        text = (
            "Michael: Agreed.\n"
            "Sarah: Before we close, let's recap our decisions. "
            "The dashboard integration deadline is Friday, the updated UI mockups are due Thursday, "
            "database optimization will be completed within two days, and the notification module will be completed by Monday.\n"
            "End of Meeting"
        )
        result = analyze(text)
        self.assertEqual(len(result["action_items"]), 4)
        deadlines = [item["deadline"] for item in result["action_items"]]
        self.assertIn("within two days", deadlines)
        self.assertIn("by Monday", deadlines)
        person_names = {e["text"] for e in result["entities"] if e["label"] == "PERSON"}
        self.assertIn("Sarah", person_names)
        self.assertIn("Michael", person_names)
        self.assertNotIn("Before", person_names)
        self.assertNotIn("End", person_names)
        # Meta-sentence "recap our decisions" should not be treated as a decision
        self.assertFalse(any("recap our decisions" in d["decision"].lower() for d in result["decisions"]))


class MeetMindPersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_db = os.environ.get("MEETMIND_DB_PATH")
        import app.main as main_mod
        self._main_mod = main_mod
        self._orig_db_path = main_mod.DB_PATH
        main_mod.DB_PATH = Path(self._tmp.name) / "test_meetmind.db"
        main_mod.init_db()

    def tearDown(self) -> None:
        self._main_mod.DB_PATH = self._orig_db_path
        if self._old_db is not None:
            os.environ["MEETMIND_DB_PATH"] = self._old_db
        self._tmp.cleanup()

    def test_crud_and_action_toggle(self) -> None:
        created = analyze_meeting(
            AnalyzeRequest(
                title="Sprint Sync",
                transcript="We agreed to use FastAPI. Rahul needs to review the API contract tomorrow.",
            )
        )
        mid = created["id"]
        meetings = list_meetings()
        self.assertEqual(len(meetings), 1)
        self.assertEqual(meetings[0]["title"], "Sprint Sync")

        fetched = get_meeting(mid)
        self.assertEqual(fetched["id"], mid)
        self.assertEqual(fetched["analysis"]["action_items"][0]["status"], "Open")

        updated = update_action_item_status(mid, 0, ActionStatusUpdate(status="Completed"))
        self.assertEqual(updated["analysis"]["action_items"][0]["status"], "Completed")

        stats = dashboard_stats()
        self.assertEqual(stats["total_meetings"], 1)
        self.assertEqual(stats["completed_action_items"], 1)
        self.assertEqual(stats["open_action_items"], 0)

        deleted = delete_meeting(mid)
        self.assertEqual(deleted["status"], "deleted")
        self.assertEqual(list_meetings(), [])


if __name__ == "__main__":
    unittest.main()
