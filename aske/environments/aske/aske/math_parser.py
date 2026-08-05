"""
LaTeX Math Equivalence Checker

Compares LaTeX math expressions for mathematical equivalence.
Uses math-verify (HuggingFace) for robust symbolic comparison,
with custom clean_latex normalization and string fallback.
"""

import logging
import re

logger = logging.getLogger("math_parser")

# Try to import math-verify; fall back to SymPy if unavailable
try:
    from math_verify import parse as mv_parse, verify as mv_verify
    _HAS_MATH_VERIFY = True
except ImportError:
    _HAS_MATH_VERIFY = False
    logger.warning("math-verify not installed, falling back to SymPy")
    try:
        import signal
        from sympy import simplify
        from sympy.parsing.latex import parse_latex
        _HAS_SYMPY = True
    except ImportError:
        _HAS_SYMPY = False
        logger.warning("SymPy not installed either, using string comparison only")


def _extract_braced_content(text: str, start_pos: int) -> tuple:
    """Extract content inside balanced braces starting at start_pos. Returns (content, end_pos)."""
    if start_pos >= len(text) or text[start_pos] != '{':
        return None, start_pos
    depth, pos = 1, start_pos + 1
    while pos < len(text) and depth > 0:
        if text[pos] == '{': depth += 1
        elif text[pos] == '}': depth -= 1
        pos += 1
    if depth == 0:
        return text[start_pos + 1:pos - 1], pos
    return None, start_pos


def clean_latex(text: str) -> str:
    """Clean LaTeX string by removing common wrappers."""
    if not text:
        return ""

    text = str(text).strip()

    # Collapse newlines to spaces (boxed content may span lines)
    text = text.replace('\n', ' ')

    # Remove display math delimiters: \[ \]
    text = re.sub(r'^\\\[', '', text)
    text = re.sub(r'\\\]$', '', text)

    # Remove inline math delimiters: $ $$
    text = re.sub(r'^\$+', '', text)
    text = re.sub(r'\$+$', '', text)

    # Remove \text{...}, \mathrm{...}, \textbf{...}, etc. (keep contents)
    text = re.sub(r'\\text\w*\s*\{([^{}]*)\}', r'\1', text)
    text = re.sub(r'\\mathrm\s*\{([^{}]*)\}', r'\1', text)

    # Remove \boxed{...} wrapper (keep contents, handle nested braces)
    while r'\boxed{' in text:
        idx = text.find(r'\boxed{')
        content, end = _extract_braced_content(text, idx + 6)
        if content is not None:
            text = text[:idx] + content + text[end:]
        else:
            break

    # Handle bare boxed{...} without backslash (malformed LaTeX)
    while 'boxed{' in text:
        idx = text.find('boxed{')
        if idx > 0 and text[idx - 1] == '\\':
            break
        content, end = _extract_braced_content(text, idx + 5)
        if content is not None:
            text = text[:idx] + content + text[end:]
        else:
            break

    # Remove set/group delimiters (order matters: \left\{ before \{)
    text = text.replace(r'\left\{', '')
    text = text.replace(r'\right\}', '')
    text = text.replace(r'\left(', '(')
    text = text.replace(r'\right)', ')')
    text = text.replace(r'\left[', '[')
    text = text.replace(r'\right]', ']')
    text = text.replace(r'\{', '')
    text = text.replace(r'\}', '')

    # Strip outer square brackets used as list delimiters: [a, b] -> a, b
    stripped = text.strip()
    if stripped.startswith('[') and stripped.endswith(']'):
        text = stripped[1:-1]

    # Strip variable assignment prefix: "x = ...", "y= ...", "n =..." etc.
    text = re.sub(r'^[a-zA-Z]\s*=\s*', '', text)

    # Remove LaTeX spacing/newline commands: \\, \ , \, \; \: \! \quad \qquad
    text = text.replace('\\\\', ' ')  # \\ (newline) — must come before \ <space>
    text = text.replace(r'\quad', ' ')
    text = text.replace(r'\qquad', ' ')
    text = re.sub(r'\\[,;:!] ?', '', text)
    text = re.sub(r'\\ ', ' ', text)  # \<space> is a LaTeX spacing command

    # Normalize fraction commands
    text = text.replace(r'\dfrac', r'\frac')
    text = text.replace(r'\tfrac', r'\frac')

    # Normalize plain fractions like "1/3" or "-7/2" to \frac{...}{...}
    # Only when the entire expression is a simple fraction (not part of something bigger)
    text = re.sub(r'^(-?\d+)\s*/\s*(\d+)$', r'\\frac{\1}{\2}', text.strip())

    return text.strip()


def normalize_string(text: str) -> str:
    """Normalize a string for comparison by removing whitespace and common LaTeX."""
    s = clean_latex(text)
    # Remove all whitespace
    s = re.sub(r'\s+', '', s)
    # Lowercase for case-insensitive comparison
    return s.lower()


def _is_text_only(s: str) -> bool:
    """Check if a string is plain text with no LaTeX math commands."""
    math_indicators = [
        '\\frac', '\\sqrt', '\\sum', '\\int', '\\prod',
        '\\lim', '\\sin', '\\cos', '\\tan', '\\log',
        '^', '_', '{', '}',
    ]
    return not any(ind in s for ind in math_indicators)


def _normalize_text(s: str) -> str:
    """Normalize a text answer for fuzzy comparison (case, punctuation, plurals)."""
    s = s.lower().strip().rstrip('.')
    s = re.sub(r'\s+', ' ', s)
    # Simple depluralization for trailing 's'
    if s.endswith('s') and not s.endswith('ss'):
        s = s[:-1]
    return s


def _is_no_solution(s: str) -> bool:
    """Check if text indicates no solution exists (any variant)."""
    s = s.lower().strip().rstrip('.')
    if s in ('none', 'undefined', 'impossible', 'dne', 'does not exist'):
        return True
    if re.match(r'^no\b.*\b(solution|answer|value|root|exist|integer|real)', s):
        return True
    # Empty set: \emptyset, \varnothing, or empty delimiters (), [], {}
    # Note: clean_latex strips \left/\right/\{/\}, so {} becomes empty string
    stripped = re.sub(r'\s+', '', s)
    if stripped in ('()', '[]', r'\emptyset', r'\varnothing'):
        return True
    return False


def _strip_math_delimiters(text: str) -> str:
    """Strip outer math delimiters ($, $$, \\[, \\]) and LaTeX spacing commands."""
    s = str(text).strip()
    s = re.sub(r'^\\\[', '', s)
    s = re.sub(r'\\\]$', '', s)
    s = re.sub(r'^\$+', '', s)
    s = re.sub(r'\$+$', '', s)
    # Strip LaTeX spacing: \\ first (newline), then \ (space)
    s = s.replace('\\\\', ' ')
    s = re.sub(r'\\ ', ' ', s)
    return s.strip()


def are_equivalent(expr1: str, expr2: str) -> bool:
    """
    Check if two LaTeX expressions are mathematically equivalent.

    Strategy (in order):
      1. math-verify on raw expressions (just strip math delimiters, wrap in $...$)
      2. clean_latex + math-verify (handles \boxed, \text, etc.)
      3. Normalized string comparison (whitespace/case insensitive)
      4. Comma-separated set comparison (handles reordering)
      5. Text-only fuzzy comparison (handles plurals, case)
      6. SymPy fallback (if math-verify unavailable)
    """
    if not expr1 and not expr2:
        return True
    if not expr1 or not expr2:
        return False

    # 1. math-verify on raw expressions (minimal preprocessing)
    # Strip only math delimiters and wrap in $...$ to force LaTeX parsing
    if _HAS_MATH_VERIFY:
        raw1 = _strip_math_delimiters(expr1)
        raw2 = _strip_math_delimiters(expr2)
        if raw1 and raw2:
            try:
                parsed1 = mv_parse(f"${raw1}$")
                parsed2 = mv_parse(f"${raw2}$")
                if mv_verify(parsed2, parsed1):
                    return True
            except Exception:
                pass

    # Apply full cleaning for fallback comparisons
    cleaned1 = clean_latex(expr1)
    cleaned2 = clean_latex(expr2)

    if not cleaned1 and not cleaned2:
        return True
    # If one side cleaned to empty (e.g. empty set \left\{\right\}),
    # check if the other side is a "no solution" variant
    if not cleaned1 or not cleaned2:
        nonempty = cleaned1 or cleaned2
        if _is_no_solution(nonempty):
            return True
        return False

    # 2. math-verify on cleaned expressions (handles \boxed, \text, assignment prefixes, etc.)
    if _HAS_MATH_VERIFY:
        try:
            parsed1 = mv_parse(f"${cleaned1}$")
            parsed2 = mv_parse(f"${cleaned2}$")
            if mv_verify(parsed2, parsed1):
                return True
        except Exception:
            pass

    # 3. Normalized string comparison
    if normalize_string(cleaned1) == normalize_string(cleaned2):
        return True

    # 4. Comma-separated set comparison (handles different ordering)
    if ',' in cleaned1 or ',' in cleaned2:
        set1 = {normalize_string(x) for x in cleaned1.split(',')}
        set2 = {normalize_string(x) for x in cleaned2.split(',')}
        if set1 and set2 and set1 == set2:
            return True

    # 5. Text-only fuzzy comparison (handles plurals, case, "no solution" variants)
    if _is_text_only(cleaned1) and _is_text_only(cleaned2):
        if _normalize_text(cleaned1) == _normalize_text(cleaned2):
            return True
        if _is_no_solution(cleaned1) and _is_no_solution(cleaned2):
            return True

    # 6. SymPy fallback (if math-verify unavailable)
    if not _HAS_MATH_VERIFY and _HAS_SYMPY:
        def _timeout_handler(signum, frame):
            raise TimeoutError()

        def do_symbolic_compare():
            p1 = parse_latex(cleaned1)
            p2 = parse_latex(cleaned2)
            return simplify(p1 - p2) == 0

        try:
            old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(2)
            try:
                result = do_symbolic_compare()
                if result is True:
                    return True
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)
        except Exception:
            pass

    return False


def extract_answer_from_response(text: str):
    """
    Extract the final answer from a model's response text.

    Looks for \\boxed{...} first (handling nested braces),
    then falls back to taking the last non-punctuation word.
    """
    if not text:
        return None

    # Find all \boxed{...} occurrences, prefer the last complete one
    boxed_tag = r'\boxed{'
    positions = []
    start = 0
    while True:
        idx = text.find(boxed_tag, start)
        if idx == -1:
            break
        positions.append(idx)
        start = idx + 1

    # Try from last to first, return the last one with balanced braces
    last_incomplete = None
    for boxed_start in reversed(positions):
        start_pos = boxed_start + len(boxed_tag)
        brace_count = 1
        pos = start_pos
        while pos < len(text) and brace_count > 0:
            if text[pos] == '{':
                brace_count += 1
            elif text[pos] == '}':
                brace_count -= 1
            pos += 1
        if brace_count == 0:
            return text[start_pos:pos-1].strip()
        # Remember the last incomplete boxed (first one we encounter going backwards)
        if last_incomplete is None:
            last_incomplete = text[start_pos:].strip()

    # If only incomplete boxed found, return it
    if last_incomplete is not None:
        return last_incomplete

    # Fallback: last word, strip punctuation
    words = text.split()
    filtered_words = [w.strip('.$') for w in words if w.strip('.$')]
    if filtered_words:
        return filtered_words[-1]

    return None


# ---------------------------------------------------------------------------
# Multiple-choice grading
#
# Models express the same MC answer in different surface forms — "B", "B)",
# "(B)", "C) Standard Correction", or the option text alone ("Standard
# Correction"). are_equivalent treats these as different, manufacturing a
# spurious capability gap between two boundary models that actually agree. We
# canonicalize every answer to its option *label* and compare on that.
#
# Detection is conservative and anchored on the cross-check answer: we only switch into
# MC grading when (a) the question contains a sequential option list of one
# scheme (letters / Roman numerals / digits) and (b) the cross-check answer itself
# resolves to one of those options. Otherwise we return None and the caller
# falls back to are_equivalent. The option-marker delimiter is ")" or "."
# followed by whitespace — never ":" — so stem boilerplate like "Case A:",
# "Condition B:", or "Rule 1:" (ubiquitous in logic-puzzle questions) is not
# mistaken for an option list.
# ---------------------------------------------------------------------------

_MC_SCHEMES = {
    "letter": [chr(c) for c in range(ord("A"), ord("Z") + 1)],
    "roman": ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"],
    "digit": [str(n) for n in range(1, 11)],
}


def _option_marker_re(label: str) -> "re.Pattern":
    """Regex for `label` used as an option marker: at a line start or after
    whitespace/( /[, the label, then ')' or '.' followed by whitespace.
    Colon is intentionally excluded (stem text uses 'Case A:', 'Rule 1:')."""
    return re.compile(
        r"(?:(?<=^)|(?<=[\s(\[]))" + re.escape(label) + r"[).]\s",
        re.MULTILINE | re.IGNORECASE,
    )


def _parse_mc_options(question_text: str) -> dict | None:
    """Parse a sequential option list from a question. Returns {LABEL:
    normalized_text} for the scheme yielding the most options (>=2), else None."""
    if not question_text:
        return None
    best = None
    for labels in _MC_SCHEMES.values():
        markers = []  # (label, marker_start, content_start)
        search_from = 0
        for lab in labels:
            m = _option_marker_re(lab).search(question_text, search_from)
            if not m:
                break
            markers.append((lab, m.start(), m.end()))
            search_from = m.end()
        if len(markers) >= 2:
            opts = {}
            for i, (lab, _ms, cstart) in enumerate(markers):
                # text runs from after this marker to the start of the next one.
                cend = markers[i + 1][1] if i + 1 < len(markers) else len(question_text)
                text = question_text[cstart:cend]
                opts[lab] = _normalize_text(text.strip().strip("'\"`*").strip())
            if best is None or len(opts) > len(best):
                best = opts
    return best


def _resolve_option_label(answer: str, options: dict) -> str | None:
    """Map an answer to one of `options`' labels, or None if it doesn't.

    Tries (1) an explicit leading label ("B", "B)", "(B)", "III) text"), then
    (2) an exact match of the answer text to an option's text."""
    if not answer:
        return None
    s = clean_latex(answer).strip().strip("*`").strip().strip("'\"").strip()
    # 1. explicit leading label. The "." delimiter must NOT be followed by a
    # digit, so a decimal answer like "3.03" is not mistaken for label "3".
    for lab in options:
        if re.match(r"^[\(\[]?\s*" + re.escape(lab) + r"\s*(?:[):]|\.(?!\d)|$)", s, re.IGNORECASE):
            return lab
    # 2. option-text match (model gave the choice text without a label)
    norm = _normalize_text(s)
    if norm:
        for lab, txt in options.items():
            if txt and norm == txt:
                return lab
    return None


def grade_mc_answer(extracted: str, key: str, question_text: str):
    """Grade `extracted` against `key` for a multiple-choice question.

    Returns True/False when the question is MC (per the conservative,
    key-anchored detection above) and `extracted` resolves to a label; returns
    None otherwise, signalling the caller to fall back to are_equivalent."""
    if not extracted or not key or not question_text:
        return None
    options = _parse_mc_options(question_text)
    if not options:
        return None
    key_label = _resolve_option_label(key, options)
    if key_label is None:
        return None  # key isn't an option -> not MC (or malformed); fall back
    ext_label = _resolve_option_label(extracted, options)
    if ext_label is None:
        return None  # can't canonicalize this answer; fall back
    return ext_label == key_label


def check_answer(student_answer: str, correct_answer: str) -> dict:
    """
    Check a student's answer against the correct answer.

    Returns a dict with 'correct' bool and parsed representations.
    """
    return {
        'correct': are_equivalent(student_answer, correct_answer),
        'student': clean_latex(student_answer),
        'expected': clean_latex(correct_answer),
    }


if __name__ == "__main__":
    test_cases = [
        (r"\frac{5}{4}x", r"\frac{5x}{4}", True),
        (r"3x + 2x", r"5x", True),
        (r"x^2 - 1", r"(x+1)(x-1)", True),
        (r"\sin^2(x) + \cos^2(x)", r"1", True),
        (r"\frac{5}{4}x", r"\frac{4}{5}x", False),
        (r"$\boxed{\frac{5}{4}x}$", r"\boxed{\dfrac{5x}{4}}", True),
        (r"x = \frac{7}{2}", r"\frac{7}{2}", True),
        (r"y = 42", r"42", True),
        (r"1/3", r"\frac{1}{3}", True),
        (r"-7/2", r"\frac{-7}{2}", True),
        ("", "", True),
        ("", r"\frac{1}{2}", False),
        # Regression cases from eval failures
        (r"\text{No integer area exists.}", "No integer area exists.", True),
        (r"\frac{1 + \sqrt{5}}{1}", r"\frac{1 + \sqrt{5}}{1}", True),
        ("1,11,19,29", "1, 11, 19, 29", True),
        (r"\text{no real solution}", r"\text{No real solutions}", True),
        (r"\frac{1 + \sqrt{5}}{2}", r"\frac{1+\sqrt{5}}{2}", True),
        (r"\left\{ -2, 3 \right\}", "3, -2", True),
        (r"x = \frac{5 \pm \sqrt{13}}{4}", r"x = \frac{5 \pm \sqrt{13}}{4}", True),
        ("0", "boxed{0}", True),
        # LaTeX spacing commands (\ , \quad) should not break matching
        (r"\left( \frac{3(1 + \sqrt{11})}{10},\ \frac{-1 + 9\sqrt{11}}{10} \right),\ \left( \frac{3(1 - \sqrt{11})}{10},\ \frac{-1 - 9\sqrt{11}}{10} \right)",
         r"\left( \frac{3 + 3\sqrt{11}}{10}, \frac{-1 + 9\sqrt{11}}{10} \right), \left( \frac{3 - 3\sqrt{11}}{10}, \frac{-1 - 9\sqrt{11}}{10} \right)", True),
        # False positive regression: "2" must not match "2 ± 2i"
        ("2", r"2 \pm 2i", False),
        # "No solution" equivalence class
        (r"\text{No real solutions}", r"\text{No solutions}", True),
        (r"\text{No real solutions}", r"\text{None}", True),
        (r"\text{None}", r"\text{No solutions}", True),
        # Empty set variants should match "no solution"
        (r"\emptyset", r"\text{No solutions}", True),
        (r"\left\{ \right\}", r"\text{No real solutions}", True),
        ("()", r"\text{None}", True),
        ("[]", r"\text{No solution}", True),
    ]

    print(f"Backend: {'math-verify' if _HAS_MATH_VERIFY else 'sympy' if _HAS_SYMPY else 'string-only'}")
    print("Testing are_equivalent:")
    for expr1, expr2, expected in test_cases:
        result = are_equivalent(expr1, expr2)
        status = "✓" if result == expected else "✗"
        print(f"  {status} {repr(expr1)} vs {repr(expr2)} -> {result}")

    # Multiple-choice grading (grade_mc_answer): (extracted, key, question, expected)
    _q_letter = (
        "...\nA) Immediate Manifestation\nB) Restricted Harassment\n"
        "C) Standard Correction\nD) Nullified Discipline"
    )
    _q_roman = (
        "Case A: foo. Case B: bar.\n"
        "I) Knott and Porter only\nII) Porter and West only\n"
        "III) Vance only\nIV) Knott, Porter, and West only"
    )
    _q_mathmc = "What is 2+2? A) 3 B) 4 C) 5"
    mc_cases = [
        # format-mismatch artifacts that must grade equal
        ("B)", "B", _q_letter, True),
        ("C) Standard Correction", "C", _q_letter, True),
        ("Standard Correction", "C", _q_letter, True),     # option text, no label
        ("\\text{C) Standard Correction}", "C", _q_letter, True),
        ("III", "III", _q_roman, True),
        ("III) Vance only", "III", _q_roman, True),
        ("II", "III", _q_roman, False),                    # genuinely wrong choice
        ("B", "4", _q_mathmc, True),                        # math MC: letter vs value
        # false-positive guards: must return None (fall back to are_equivalent)
        ("12", "12", "Case A: foo. Case B: bar. What is 3+9?", None),
        ("7", "7", "Steps: 1. do this. 2. do that. Result?", None),
        ("5", "5", "(A) denotes the region. Area?", None),
        ("\\frac{1}{2}", "\\frac{1}{2}", "Simplify 2/4", None),
    ]
    print("Testing grade_mc_answer:")
    for ext, key, q, expected in mc_cases:
        result = grade_mc_answer(ext, key, q)
        status = "✓" if result == expected else "✗"
        print(f"  {status} grade({ext!r}, {key!r}) -> {result}  (want {expected})")
