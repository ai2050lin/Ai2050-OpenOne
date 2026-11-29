"""Write this research line's completed tests to its single authoritative journal."""
import re
from pathlib import Path

from filelock import FileLock


ROOT = Path(__file__).resolve().parents[2]
MEMO = ROOT / "research/gpt5/docs/AGI_GPT5_MEMO.md"
LOCK = ROOT / "tests/gpt5_temp/.research-memo.lock"
HEADING = re.compile(r"^## Phase (\d+(?:\.\d+)?): ([^\r\n]+)$", re.M)
SUBHEADING = re.compile(r"^( {0,3})#{1,6}(?=[ \t]|$)")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


def marker(phase):
    return f"<!-- source-phase: glm5/{phase} -->"


def _subheadings(text):
    lines = []
    opened = None
    for line in text.splitlines(keepends=True):
        fence = FENCE.match(line)
        if opened:
            if fence and fence[1][0] == opened[0] and len(fence[1]) >= len(opened) and not fence[2].strip():
                opened = None
        elif fence and (fence[1][0] == "~" or "`" not in fence[2]):
            opened = fence[1]
        else:
            line = SUBHEADING.sub(r"\g<1>###", line, count=1)
        lines.append(line)
    return "".join(lines)


def append_record(section, receipt=None, source_phase=None):
    text = section.strip()
    heading = HEADING.match(text)
    if not heading:
        raise ValueError("A complete Phase heading is required")
    body = _subheadings(text[heading.end():])
    phase = source_phase or heading[1]
    key = f"<!-- study-key: phase/{phase} -->"
    with FileLock(str(LOCK)):
        previous = MEMO.read_text("utf8")
        existing = next((tag for tag in (key, marker(phase)) if tag in previous), None)
        if existing:
            entry = re.split(r"^## Phase ", previous.split(existing, 1)[1], maxsplit=1, flags=re.M)[0]
            if receipt and receipt not in entry:
                raise ValueError("A different receipt already exists for this research phase")
            return
        if receipt and f"回执 {receipt}。" in previous:
            return
        number = max((int(m[1].split('.')[0]) for m in HEADING.finditer(previous)), default=0) + 1
        with MEMO.open("a", encoding="utf8") as stream:
            stream.write(f"\n\n## Phase {number}: {heading[2]}\n\n{key}\n" + body + "\n")


def append_note(text, identifier):
    with FileLock(str(LOCK)):
        previous = MEMO.read_text("utf8")
        if identifier not in previous and _subheadings(identifier) not in previous:
            with MEMO.open("a", encoding="utf8") as stream:
                stream.write("\n\n" + _subheadings(text.strip()) + "\n")
