"""Part 3 evaluation: three questions with captured answers and source excerpts."""
import json
from pathlib import Path
from rag import ROOT, answer_question, get_collection

QUESTIONS = [
    "What percentage of the course grade comes from assignments?",
    "Does CPSC 254 have a final exam?",
    "What are the instructor's office hours?",
]


def main():
    get_collection()
    rows = []
    for n, question in enumerate(QUESTIONS, start=1):
        result = answer_question(question)
        print(f"\n{'=' * 65}\nQUESTION {n}: {question}")
        print("ANSWER:", result["answer"])
        print("SUPPORTING RETRIEVED SYLLABUS TEXT:")
        for source in result["sources"]:
            print(f"  Page {source['page']}: {source['text']!r}")
        print("RATINGS: Fill in accuracy, completeness, relevance (0-2) after reviewing")
        result["ratings"] = {
            "accuracy": None,
            "completeness": None,
            "relevance": None,
            "justification": "Fill in after checking the answer against the syllabus",
            "unsupported_claims_or_omissions": "Fill in after checking",
        }
        rows.append(result)

    output = ROOT / "rag_eval_results.json"
    output.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved evaluation output to {output}")
    print("Review the answers and give each criterion a 0, 1, or 2 rating in the report.")


if __name__ == "__main__":
    main()
