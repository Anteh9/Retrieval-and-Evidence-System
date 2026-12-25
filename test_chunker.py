import json
import os
import tempfile
import unittest
from pathlib import Path

from modules.chunker import ensure_processed_chunks


class ProcessedChunkCacheTests(unittest.TestCase):
    def test_rebuilds_valid_cache_when_a_source_is_newer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / "elections.csv"
            budget_path = root / "budget.txt"
            cache_path = root / "chunks.json"
            csv_path.write_text(
                "Year,Old Region,New Region,Code,Candidate,Party,Votes,Votes(%)\n"
                "2024,Region,Region,1,Person,Party,100,50\n",
                encoding="utf-8",
            )
            budget_path.write_text("Fresh budget source sentence.", encoding="utf-8")
            cache_path.write_text(
                json.dumps([{"text": "stale cached text", "source": "old", "chunk_id": 0}]),
                encoding="utf-8",
            )
            old_timestamp = min(
                csv_path.stat().st_mtime_ns,
                budget_path.stat().st_mtime_ns,
            ) - 1_000_000_000
            os.utime(cache_path, ns=(old_timestamp, old_timestamp))

            chunks = ensure_processed_chunks(
                output_path=cache_path,
                csv_path=csv_path,
                budget_path=budget_path,
            )

        self.assertIn("Fresh budget source sentence.", [chunk["text"] for chunk in chunks])
        self.assertNotIn("stale cached text", [chunk["text"] for chunk in chunks])


if __name__ == "__main__":
    unittest.main()
