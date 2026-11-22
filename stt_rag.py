"""Assignment 4 Part 4: spoken syllabus questions -> STT -> RAG answer.

Based on the course's SpeechRecognition example, with microphone recording
using sounddevice (no PyAudio required) and a WAV-file fallback.
"""

import argparse
import io
import sys
import wave
from pathlib import Path

import speech_recognition as sr

from rag import answer_question


def record_microphone(seconds: float) -> sr.AudioData:
    """Record mono 16-bit PCM WAV in memory for SpeechRecognition."""
    import sounddevice as sd

    sample_rate = 16000
    print(f"Recording for {seconds:g} seconds. Speak your syllabus question now...")
    samples = sd.rec(
        int(seconds * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="int16",
    )
    sd.wait()
    print("Recording complete.")

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(samples.tobytes())
    buffer.seek(0)
    with sr.AudioFile(buffer) as source:
        return sr.Recognizer().record(source)


def load_audio_file(filename: Path) -> sr.AudioData:
    """Load a WAV, AIFF, or FLAC question recording."""
    if not filename.is_file():
        raise FileNotFoundError(f"Audio file not found: {filename}")
    with sr.AudioFile(str(filename)) as source:
        return sr.Recognizer().record(source)


def main() -> None:
    parser = argparse.ArgumentParser(description="Speech-to-text syllabus RAG")
    parser.add_argument("--audio", type=Path, help="Use a WAV/AIFF/FLAC file instead of a microphone")
    parser.add_argument("--seconds", type=float, default=7, help="Microphone duration, default 7 seconds")
    parser.add_argument("--list-devices", action="store_true", help="Show microphone devices")
    args = parser.parse_args()

    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return

    try:
        if args.audio:
            print(f"Loading question audio: {args.audio}")
            audio = load_audio_file(args.audio)
        else:
            if args.seconds <= 0:
                parser.error("--seconds must be positive")
            audio = record_microphone(args.seconds)

        print("Transcribing speech...")
        recognizer = sr.Recognizer()
        question = recognizer.recognize_google(audio, language="en-US").strip()
        if not question:
            print("No speech was recognized. Please try again.")
            return

        print(f"\nTRANSCRIPTION: {question}")
        result = answer_question(question)
        print(f"\nRAG ANSWER: {result['answer']}")
        pages = sorted({source["page"] for source in result["sources"]})
        print(f"RETRIEVED SYLLABUS PAGES: {pages}")
    except sr.UnknownValueError:
        print("Speech was not understood. Try speaking more clearly or use --audio.")
        sys.exit(1)
    except sr.RequestError as exc:
        print(f"Speech recognition service failed: {exc}")
        print("Check your internet connection; alternatively retry with an audio file.")
        sys.exit(1)
    except Exception as exc:
        print(f"STT/RAG failed: {type(exc).__name__}: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
