from __future__ import annotations
import os
import re

# Same extraction and grading as OODmethod/ood_repro/data.py.

def last_boxed(text):
    """Read the final boxed answer, including the dataset's unbraced form."""
    markers = list(re.finditer(r"\\(?:boxed|fbox)(?![A-Za-z])\s*", text))
    if not markers:
        return None
    start = markers[-1].end()
    if text[start:start + 1] != "{":
        unbraced = re.match(r"([^$\n]+)\$", text[start:])
        if unbraced:
            return unbraced[1].strip() or None
        return None
    depth = 1
    for index in range(start + 1, len(text)):
        if text[index - 1] == "\\":
            continue
        depth += (text[index] == "{") - (text[index] == "}")
        if depth == 0:
            return text[start + 1:index].strip() or None
    return None


def grade_math(parsed, gold):
    if parsed is None:
        return False, "no_boxed_answer"
    if parsed == gold:
        return True, "exact"
    from math_verify import LatexExtractionConfig, parse, verify
    from math_verify.errors import TimeoutException
    config = [LatexExtractionConfig()]
    # Math-Verify 0.8's Windows timeout wrapper cannot pickle its worker.
    timeout = 5 if os.name == "posix" else None
    try:
        expected = parse(f"${gold}$", extraction_config=config, fallback_mode="no_fallback",
                         parsing_timeout=timeout, raise_on_error=True)
        actual = parse(f"${parsed}$", extraction_config=config, fallback_mode="no_fallback",
                       parsing_timeout=timeout, raise_on_error=True)
        if not expected:
            return False, "reference_parse_failure"
        if not actual:
            return False, "prediction_parse_failure"
        return bool(verify(expected, actual, timeout_seconds=timeout, raise_on_error=True)), "symbolic"
    except TimeoutException:
        return False, "grader_timeout"
    except (ValueError, TypeError, ArithmeticError, RuntimeError):
        return False, "grader_error"

