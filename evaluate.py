"""
Offline evaluation of the assistant on the sample handbook.

Runs WITHOUT a Gemini key (extractive mode), so results are reproducible.

Two question sets:
  DEV      - used while tuning the support gate (MIN_COVERAGE, DOMAIN_STOP_WORDS).
             Results on this set are optimistic because the gate was tuned on it.
  HELD_OUT - written after the gate was fixed and NOT used for tuning.
             This is the honest estimate of how the assistant behaves.

For each question we check
  - answerable:   supported=True, and the best passage comes from the expected page
  - unanswerable: supported=False (refused, not hallucinated)
"""
import os
import sys
from pathlib import Path

import kb

# Keep the run deterministic and offline even if a key is set in the environment.
os.environ.pop("GEMINI_API_KEY", None)

HERE = Path(__file__).parent
PDF = HERE / "sample_docs" / "halcyon_employee_handbook.pdf"

# (question, expected_supported, expected_page or None)
DEV = [
    ("How many days of annual leave do full-time employees get?", True, 2),
    ("Can unused annual leave be carried forward?", True, 2),
    ("How many sick leave days are allowed per year?", True, 2),
    ("What is the deadline to submit an expense claim?", True, 3),
    ("What is the meal allowance during domestic business travel?", True, 3),
    ("Is business class travel allowed?", True, 3),
    ("Can I work from home?", True, 4),
    ("How often do I need to change my password?", True, 4),
    ("What should I do if I lose my company laptop?", True, 4),
    ("How much paternity leave do new fathers get?", True, 2),
    ("What is the company policy on stock options for senior engineers?", False, None),
    ("What is the office dress code?", False, None),
    ("Who is the CEO of the company?", False, None),
    ("What is the recipe for chocolate cake?", False, None),
    ("What is the weather like today?", False, None),
]

# Written before the final gate was run. Do not tune on these.
HELD_OUT = [
    ("What is the maximum number of annual leave days I can carry over?", True, 2),
    ("Do I need a doctor's note if I am sick for three days?", True, 2),
    ("How long do I have to claim back money I spent on travel?", True, 3),
    ("When do leave requests need to be submitted?", True, 2),
    ("Is maternity leave paid?", True, 2),
    ("Can I use the VPN on public wifi?", True, 4),
    ("What happens if my laptop is stolen?", True, 4),
    ("Who should I contact about a lost device?", True, 4),
    ("What is the health insurance coverage for dependants?", False, None),
    ("How many public holidays are there in a year?", False, None),
    ("What is the salary band for a senior engineer?", False, None),
    ("Can I expense my gym membership?", False, None),
    ("Who approves my annual leave?", False, None),
    ("What is the process for ordering new office furniture?", False, None),
]


def run_set(name: str, index: kb.KnowledgeBase, cases, show: bool) -> tuple[int, int]:
    passed = 0
    for question, expect_supported, expect_page in cases:
        ans = kb.answer_question(index, question)
        top = ans.sources[0] if ans.sources else None
        top_page = top.chunk.page if top else None

        ok = ans.supported == expect_supported
        if ok and expect_supported and expect_page is not None:
            ok = top_page == expect_page
        passed += ok

        if show or not ok:
            status = "PASS" if ok else "FAIL"
            print(f"[{status}] supported={ans.supported!s:5} top_page={top_page}")
            print(f"       Q: {question}")
            print(f"       A: {ans.text}\n")
    print(f"{name}: {passed}/{len(cases)} passed\n")
    return passed, len(cases)


def main() -> int:
    index = kb.KnowledgeBase(kb.load_pdf(str(PDF), PDF.name))
    print("=== DEV set (used for tuning) ===")
    run_set("DEV", index, DEV, show=False)
    print("=== HELD-OUT set (not used for tuning) ===")
    p, n = run_set("HELD-OUT", index, HELD_OUT, show=True)
    return 0 if p == n else 1


if __name__ == "__main__":
    sys.exit(main())
