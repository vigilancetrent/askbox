"""Answer synthesis with citations."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from askbox import Box


CORPUS = {
    "support.md": (
        "# Support Policy\n\n"
        "Premium customers receive 24/7 support with a 1-hour response SLA."
    ),
    "refunds.md": (
        "# Refunds\n\n"
        "Refunds may be requested within 30 days of the original purchase. "
        "Refunds are processed to the original payment method within 5-7 business days."
    ),
    "uptime.md": (
        "# Uptime SLA\n\n"
        "We commit to 99.9% monthly uptime."
    ),
}


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, body in CORPUS.items():
            (root / name).write_text(body)

        box = Box.from_path(root, db_path=str(root / "support.askbox"))

        question = "What's the refund window and how long do refunds take?"
        answer = box.ask(question)

        print(f"Q: {question}")
        print()
        print("A:")
        print(answer.text)
        print()
        print(f"Model: {answer.model or '(none — set ANTHROPIC_API_KEY or OPENAI_API_KEY)'}")
        print(f"Tokens: prompt={answer.prompt_tokens} completion={answer.completion_tokens}")
        print()
        print("Citations:")
        for i, hit in enumerate(answer.citations, start=1):
            print(f"  [{i}] {Path(hit.source).name}  score={hit.score:.4f}")

        if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENAI_API_KEY")):
            print()
            print("Tip: export ANTHROPIC_API_KEY=... to enable real synthesis.")


if __name__ == "__main__":
    main()
