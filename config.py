"""
config.py — Shared configuration, corruption helpers, and JSON parsing.
"""

import random
import re
import json

# ── Arithmetic questions (text → answer) ──────────────────────────────────────

QUESTIONS = [
    # Addition
    ("two plus three",              5),
    ("eight plus one",              9),
    ("seven plus six",             13),
    ("fourteen plus five",         19),
    ("twenty plus eleven",         31),
    ("thirty three plus eight",    41),
    ("forty plus seventeen",       57),
    ("twelve plus twenty six",     38),
    ("fifty one plus nine",        60),
    ("six plus forty four",        50),
    # Subtraction
    ("twelve minus four",           8),
    ("eleven minus seven",          4),
    ("twenty minus thirteen",       7),
    ("thirty minus nine",          21),
    ("fifty minus twenty two",     28),
    ("forty five minus six",       39),
    ("sixty minus thirty one",     29),
    ("eighteen minus five",        13),
    ("twenty seven minus eight",   19),
    ("forty minus fifteen",        25),
    # Multiplication
    ("five times three",           15),
    ("nine times two",             18),
    ("six times eight",            48),
    ("four times seven",           28),
    ("three times eleven",         33),
    ("seven times five",           35),
    ("eight times nine",           72),
    ("two times twelve",           24),
    ("six times six",              36),
    ("four times four",            16),
    # Division
    ("twenty divided by five",      4),
    ("sixteen divided by four",     4),
    ("thirty divided by six",       5),
    ("forty two divided by seven",  6),
    ("sixty divided by twelve",     5),
    ("eighty one divided by nine",  9),
    ("twenty four divided by eight", 3),
    ("fifty divided by ten",        5),
    ("thirty six divided by four",  9),
    ("forty eight divided by six",  8),
    # Mixed / two-step phrasing
    ("three squared",               9),
    ("two cubed",                   8),
    ("double seven",               14),
    ("half of thirty",             15),
    ("triple four",                12),
    ("square root of sixteen",      4),
    ("square root of twenty five",  5),
    ("one dozen",                  12),
    ("a score",                    20),
    ("a gross divided by twelve",  12),
]

NQ       = len(QUESTIONS)
ALPHABET = "abcdefghijklmnopqrstuvwxyz"


# ── Character-level corruption ─────────────────────────────────────────────────

def corrupt_letters(text: str, eps: float, rng: random.Random) -> str:
    """Replace each letter independently with probability eps."""
    chars = list(text)
    for i, ch in enumerate(chars):
        if ch.lower() in ALPHABET and rng.random() < eps:
            replacement = rng.choice(ALPHABET.replace(ch.lower(), ""))
            chars[i] = replacement.upper() if ch.isupper() else replacement
    return "".join(chars)


# ── Prompt builder ─────────────────────────────────────────────────────────────

def build_prompt(corrupted_questions: list[str]) -> str:
    header = (
        "Answer these arithmetic questions.\n"
        "Return ONLY a JSON object mapping question numbers to integer answers.\n"
        'Example: {"1": 15, "2": 9}\n\n'
    )
    body = "\n".join(f"{i+1}) {q}" for i, q in enumerate(corrupted_questions))
    return header + body


# ── JSON parsing helpers ───────────────────────────────────────────────────────

_SENTINEL = object()  # returned when the model replies null/None


def safe_eval_int(val):
    """
    Evaluate a simple arithmetic expression (e.g. '12 - 4') to int.
    Returns _SENTINEL if the value is None/null (model couldn't parse the question).
    """
    if val is None:
        return _SENTINEL
    if isinstance(val, int):
        return val
    s = str(val).strip()
    if re.fullmatch(r"[\d\s\+\-\*\/\.]+", s):
        return int(eval(s))
    raise ValueError(f"Unsafe or unparseable value: {s!r}")


def preprocess_json_expressions(text: str) -> str:
    """
    Evaluate bare arithmetic expressions in JSON values before json.loads,
    e.g. {"1": 12 - 4} → {"1": 8}.
    """
    def eval_match(m):
        try:
            return f": {int(eval(m.group(1)))}"
        except Exception:
            return m.group(0)

    return re.sub(r":\s*([\d][\d\s\+\-\*\/\.]*[\d])", eval_match, text)


def _extract_outer_braces(text: str) -> str:
    """Return the substring from the first { to its matching }."""
    start = text.find("{")
    if start == -1:
        raise ValueError(f"No '{{' found in: {text!r}")
    depth, i = 0, start
    while i < len(text):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
        i += 1
    raise ValueError(f"Unmatched '{{' in: {text!r}")


def _sanitize_json_values(text: str) -> str:
    """
    Replace JSON values that are not a number, null, or a quoted string with null.
    Works key-by-key so prose like  "7": erenel is undefined, "8": 48  is salvaged.
    """
    def replace_value(m):
        val = m.group(2).strip()
        # Keep numbers, null, true, false, and quoted strings as-is
        if re.fullmatch(r'-?\d+(\.\d+)?', val):
            return m.group(0)
        if val in ("null", "true", "false"):
            return m.group(0)
        if val.startswith('"') and val.endswith('"'):
            return m.group(0)
        return m.group(1) + "null"

    # Match: "key": <everything up to the next , or }> (non-greedy)
    return re.sub(r'("[\w]+":\s*)(.*?)(?=\s*,\s*"|\s*})', replace_value, text)


def parse_json_answers(text: str, n: int) -> list:
    """
    Extract a {1..n} → int mapping from model output.
    Tolerates markdown fences, bare arithmetic values, prose values, and minor
    formatting noise. null/None values become _SENTINEL and count as incorrect.
    """
    text = re.sub(r"```[a-z]*", "", text).strip()
    text = re.sub(r"[\[\]]", "", text)        # strip stray [ ]
    text = preprocess_json_expressions(text)  # evaluate bare arithmetic
    text = _extract_outer_braces(text)        # isolate the outermost { ... }
    text = _sanitize_json_values(text)        # replace prose values with null

    obj = json.loads(text)

    for k in [str(i) for i in range(1, n + 1)]:
        if k not in obj:
            raise ValueError(f"Missing key {k!r}")
        obj[k] = safe_eval_int(obj[k])  # None → _SENTINEL, int str → int

    return [obj[str(i)] for i in range(1, n + 1)]
