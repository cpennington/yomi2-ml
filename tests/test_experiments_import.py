"""The research log's entries go into the experiments table (python/yomi/db_import.py import_experiments), each with the queue jobs it names."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from yomi import db_import


def test_entries_are_parsed_with_tags_and_body():
    text = "# Research log\n\n## Log\n\n### 2026-12-18: frozen D adapter (jobs 0350-0352)\nTags: arms specd\nResult: Gwen 66 -> 70.\n\n### 2026-12-19: next\nChange: x\n"
    rows = db_import.parse_research_log(text)
    assert [r[:2] for r in rows] == [("2026-12-18", "frozen D adapter (jobs 0350-0352)"), ("2026-12-19", "next")]
    assert rows[0][2] == "arms specd" and "Gwen 66" in rows[0][3] and "Change: x" in rows[1][3]


def test_the_real_log_parses():
    p = os.path.join(os.path.dirname(__file__), "..", "docs", "research-log.md")
    rows = db_import.parse_research_log(open(p, encoding="utf-8").read())
    assert len(rows) > 50 and all(r[0][:2] == "20" for r in rows)


def test_a_result_note_has_a_title_a_date_and_jobs():
    got = db_import.parse_result_note("# Adapters\nDate: 2026-12-18\nJobs: 0350-0352\n\n## Result\nx\n")
    assert got[:2] == ("2026-12-18", "Adapters") and got[3] == "0350-0352" and "## Result" in got[2] and "Date:" not in got[2]
    assert db_import.parse_result_note("# README\nno date here\n") is None


def test_jobs_are_linked_by_number_or_id():
    jobs = ["0350-a", "0351-b", "0418q-c", "0418s-d", "1219-e", "1227a-f", "1227f-g"]
    named = lambda text: sorted(db_import.jobs_named(text, jobs))
    assert named("jobs 0350-0352") == ["0350-a", "0351-b"]
    assert named("0418q") == ["0418q-c", "0418s-d"]
    assert named("1227f") == ["1227f-g"] and named("Jobs: 1219-e") == ["1219-e"]
    assert named("159 of 1219 pool slots, 2026-12-26") == []   # counts and dates


def test_the_real_result_notes_parse():
    d = os.path.join(os.path.dirname(__file__), "..", "docs", "results")
    notes = [f for f in os.listdir(d) if f[:2] == "20" and f.endswith(".md")]
    assert notes and all(db_import.parse_result_note(open(os.path.join(d, f), encoding="utf-8").read()) for f in notes)
