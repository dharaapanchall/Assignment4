"""Assignment 4 Part 4: syllabus question -> RAG answer -> spoken answer.

Follows the instructor's pyttsx3 TTS example. Uses your Part 3 rag.py.
"""

import argparse
import re
import sys
from pathlib import Path

import pyttsx3

from rag import answer_question


def speech_friendly(text: str) -> str:
    """Remove common Markdown formatting before speaking an LLM answer."""
    text = re.sub(r"\*\*|__|`", "", text)
    text = re.sub(r"【\s*page\s*(\d+)\s*】", r"(page \1)", text, flags=re.IGNORECASE)
    return text.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Text-to-speech syllabus RAG")
    parser.add_argument("--question", help="Syllabus question (otherwise prompted interactively)")
    parser.add_argument("--save", type=Path, help="Optionally save spoken response as a WAV file")
    args = parser.parse_args()

    question = (args.question or input("Ask a syllabus question: ")).strip()
    if not question:
        print("Please provide a question.")
        return

    try:
        result = answer_question(question)
        answer = result["answer"].strip()
        print(f"\nQUESTION: {question}")
        print(f"RAG ANSWER: {answer}")
        pages = sorted({source["page"] for source in result["sources"]})
        print(f"RETRIEVED SYLLABUS PAGES: {pages}")
        if not answer:
            print("No answer was returned, so there is nothing to speak.")
            return

        engine = pyttsx3.init()
        engine.setProperty("rate", 150)
        spoken_answer = speech_friendly(answer)
        if args.save:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            engine.save_to_file(spoken_answer, str(args.save.resolve()))
            engine.runAndWait()
            print(f"SAVED AUDIO: {args.save.resolve()}")
            # Play the saved WAV file too when running on Windows.
            if sys.platform == "win32":
                import winsound
                print("Playing spoken answer...")
                winsound.PlaySound(str(args.save.resolve()), winsound.SND_FILENAME)
        else:
            print("Playing spoken answer...")
            engine.say(spoken_answer)
            engine.runAndWait()
        print("Speech output complete.")
    except Exception as exc:
        print(f"TTS/RAG failed: {type(exc).__name__}: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()