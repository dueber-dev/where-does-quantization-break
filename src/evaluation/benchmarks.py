"""Pure prompt and answer contracts, frozen before pilot measurements."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import re

NUMBER = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
FINAL_ANSWER = re.compile(r"####[ \t]*(" + NUMBER + r")[ \t]*[.!]?[ \t\r\n]*$")
GSM_INSTRUCTION = (
    "Solve the following problem step by step. End your response with a separate "
    "line in exactly this format: #### <number>. Use only the final numeric answer "
    "after ####, with no units or currency symbols.\n\n"
)


def normalize_number(text: str) -> str | None:
    if re.fullmatch(NUMBER, text.strip()) is None:
        return None
    try:
        number = Decimal(text.strip().replace(",", ""))
    except InvalidOperation:
        return None
    if not number.is_finite():
        return None
    if number == 0:
        return "0"
    # Decimal.normalize() uses context precision and can round long completions.
    # Fixed-point formatting plus string trimming preserves every input digit.
    canonical = format(number, "f")
    return canonical.rstrip("0").rstrip(".") if "." in canonical else canonical


def extract_gsm_answer(completion: str) -> str | None:
    match = FINAL_ANSWER.search(completion)
    return normalize_number(match.group(1)) if match else None


def gsm_user_prompt(question: str) -> str:
    return GSM_INSTRUCTION + question


def arc_context(question: str) -> str:
    return f"Question: {question}\nAnswer:"


def arc_continuation(choice_text: str) -> str:
    return " " + choice_text
