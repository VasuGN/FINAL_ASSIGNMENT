"""
Unit tests for the answer pipeline. Run with: python3 test_kb.py

The Gemini call is mocked, so these tests check the control flow (gate, LLM use,
NOT_FOUND handling, error fallback) without needing network access or an API key.
"""
import os
import sys
from io import BytesIO
from pathlib import Path

from pypdf import PdfWriter

import kb

PDF = Path(__file__).parent / "sample_docs" / "halcyon_employee_handbook.pdf"
os.environ.pop("GEMINI_API_KEY", None)


def _index() -> kb.KnowledgeBase:
    return kb.KnowledgeBase(kb.load_pdf(str(PDF), PDF.name))


def test_llm_answer_is_used_when_key_set(index):
    calls = []

    def fake_llm(question, hits, api_key, model):
        calls.append(question)
        return "Employees get 12 days of sick leave per year, which does not carry forward. [1]"

    original = kb._llm_answer
    kb._llm_answer = fake_llm
    try:
        ans = kb.answer_question(index, "How many sick leave days are allowed per year?", api_key="test")
    finally:
        kb._llm_answer = original

    assert ans.supported and ans.mode == "gemini", ans
    assert "12 days" in ans.text
    assert len(calls) == 1


def test_llm_not_found_token_is_refused(index):
    original = kb._llm_answer
    kb._llm_answer = lambda *a, **k: "NOT_FOUND"
    try:
        # Passes the retrieval gate (shares 'leave' and 'annual'), so the LLM is asked
        # and its NOT_FOUND reply must turn into a refusal.
        ans = kb.answer_question(index, "Who approves my annual leave?", api_key="test")
    finally:
        kb._llm_answer = original

    assert not ans.supported, ans
    assert kb.UNSUPPORTED_MESSAGE.split(".")[0] in ans.text


def test_llm_error_falls_back_to_extractive(index):
    def broken(*a, **k):
        raise RuntimeError("quota exceeded")

    original = kb._llm_answer
    kb._llm_answer = broken
    try:
        ans = kb.answer_question(index, "How many sick leave days are allowed per year?", api_key="test")
    finally:
        kb._llm_answer = original

    assert ans.supported and ans.mode == "extractive", ans
    assert "quota exceeded" in ans.note


def test_gate_blocks_llm_call_for_unanswerable_question(index):
    calls = []
    original = kb._llm_answer
    kb._llm_answer = lambda *a, **k: calls.append(1) or "should not be used"
    try:
        ans = kb.answer_question(index, "What is the recipe for chocolate cake?", api_key="test")
    finally:
        kb._llm_answer = original

    assert not ans.supported
    assert calls == [], "LLM must not be called when the document does not cover the question"


def test_empty_question_is_rejected(index):
    try:
        kb.answer_question(index, "   ")
    except ValueError:
        return
    raise AssertionError("empty question should raise ValueError")


def test_scanned_pdf_without_text_is_rejected():
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)  # no text layer, like a scanned page
    buf = BytesIO()
    writer.write(buf)
    try:
        kb.load_pdf(buf.getvalue(), "scan.pdf")
    except kb.DocumentError as exc:
        assert "OCR" in str(exc)
        return
    raise AssertionError("a PDF with no text layer should raise DocumentError")


def main() -> int:
    index = _index()
    tests = [
        lambda: test_llm_answer_is_used_when_key_set(index),
        lambda: test_llm_not_found_token_is_refused(index),
        lambda: test_llm_error_falls_back_to_extractive(index),
        lambda: test_gate_blocks_llm_call_for_unanswerable_question(index),
        lambda: test_empty_question_is_rejected(index),
        test_scanned_pdf_without_text_is_rejected,
    ]
    failed = 0
    for test in tests:
        name = getattr(test, "__name__", "lambda")
        try:
            test()
            print("PASS", name)
        except AssertionError as exc:
            failed += 1
            print("FAIL", name, "-", exc)
    print(f"{len(tests) - failed}/{len(tests)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
