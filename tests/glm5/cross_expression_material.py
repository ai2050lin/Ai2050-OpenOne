"""Tokenized material for the Qwen3-14B event-source pilot."""

from __future__ import annotations

from itertools import product
from random import Random

SEED = 30912026
LANGUAGES = ("en", "zh")
STYLES = ("report", "verse", "python")
REGIONS = ("record_0", "record_1", "record_2", "record_3", "query", "other")
PILOT_FAMILIES = 32
FRAMES = ("archive", "log")
QUERY = {
    "en": (
        ("Which box holds parcel {target} at the latest recorded time?",
         "At the latest recorded time, by which box is parcel {target} held?"),
        ("Which box contains parcel {target} according to its most recent record?",
         "According to its most recent record, in which box is parcel {target} contained?"),
    ),
    "zh": (
        ("按该包裹的最新记录，哪个箱子收纳了包裹{target}？",
         "按该包裹的最新记录，包裹{target}被哪个箱子收纳了？"),
        ("以该包裹最近一次记录为准，哪个箱子装着包裹{target}？",
         "以该包裹最近一次记录为准，包裹{target}被装在哪个箱子里？"),
    ),
}
RULE = {
    "en": (
        "The entries of this archive are displayed out of order. Larger time numbers are later.",
        "In this log, grid order is irrelevant. Recency is determined by the numeric timestamp.",
    ),
    "zh": (
        "这份档案的记录并未按时间排列。时间编号越大，记录越晚。",
        "这份日志中的行序与先后无关。最近一次记录以数字时间戳为准。",
    ),
}


def parcels(rng, count):
    """Draw disjoint parcel IDs, keeping the same IDs across all family views."""
    vocabulary = list(map("".join, product("bdfgkmnprstvw", "aeiou", "bdfkmlnprst", "aeiou")))
    return iter(rng.sample(vocabulary, count * 2))


def render(record, language, style, frame):
    time, name, box = record
    if style == "python":
        return f'entries.append(dict(time={time}, parcel="{name}", box="{box}"))'
    if language == "zh":
        if style == "verse":
            return f"时间{time}，一笺轻落\n包裹{name}，栖于箱{box}"
        return (f"在时间{time}的观测中，包裹{name}位于箱{box}。"
                if frame == 0 else f"记录编号{time}表明箱{box}内有包裹{name}。")
    if style == "verse":
        return f"At time {time}, a page turns thin\nbox {box} holds parcel {name} within"
    return (f"The observation at time {time} found parcel {name} in box {box}."
            if frame == 0 else f"Record {time} specifies box {box} as the location of parcel {name}.")


def make_view(tokenizer, family, frame, target, records, factors, choices):
    language, style, swap, passive = factors
    query = QUERY[language][frame][passive].format(target=target)
    prefix = RULE[language][frame] + "\n"
    if style == "python":
        prefix += "entries = []\n"
    body = prefix
    regions = []
    for record in records:
        line = render(record, language, style, frame)
        regions.append((len(body), len(body) + len(line)))
        body += line + "\n"
    regions.append((len(body), len(body) + len(query)))
    body += query
    body += "\n" + ("Reply with only A or B." if language == "en" else "只回答 A 或 B。")
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": body}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    ) + "Answer:\n"
    encoding = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoding.input_ids
    start = prompt.index(body)
    offsets = encoding.offset_mapping
    # Tokens joining a line break and a space can touch two spans. Assign by
    # the first non-whitespace character of the token inside the prompt.
    positions = {name: [] for name in REGIONS}
    for i, (left, right) in enumerate(offsets):
        while left < right and prompt[left].isspace():
            left += 1
        label = next((name for name, (a, b) in zip(REGIONS[:-1], regions, strict=True)
                      if left < right and start + a <= left < start + b), "other")
        positions[label].append(i)
    source = max((i for i, record in enumerate(records) if record[1] == target),
                 key=lambda i: records[i][0])
    answer = records[source][2]
    if not all(positions.values()) or len(ids) - 1 not in positions["other"]:
        raise ValueError("unresolved source span or common endpoint")
    for variant in (answer, " " + answer):
        completed = tokenizer.encode(prompt + variant, add_special_tokens=False)
        if completed[:-1] != ids or completed[-1] not in choices[answer]:
            raise ValueError("the answer changed prompt tokenization")
    return {
        "case_id": f"pilot-{family:03d}-{language}-{style}-{swap}-{passive}",
        "family": family, "frame": FRAMES[frame], "factors": factors,
        "prompt": prompt, "token": {"ids": ids, "slots": [len(ids) - 1]},
        "target": target, "records": records, "regions": positions,
        "target_source": source, "gold": answer, "choices": choices,
    }


def pilot_rows(tokenizer):
    rng = Random(SEED)
    names = parcels(rng, PILOT_FAMILIES)
    choices = {c: sorted({tokenizer.encode(x, add_special_tokens=False)[0] for x in (c, " " + c)})
               for c in "AB"}
    if set(choices["A"]) & set(choices["B"]):
        raise ValueError("indistinguishable answer tokens")
    rows = []
    for family in range(PILOT_FAMILIES):
        frame = family % len(FRAMES)
        target, distractor = next(names), next(names)
        # Each frame balances the answer at the unswapped temporal mapping.
        initial = "AB"[(family // len(FRAMES)) % 2]
        opposite = "B" if initial == "A" else "A"
        records = [(1, target, opposite), (3, target, initial),
                   (2, distractor, "A"), (4, distractor, "B")]
        rng.shuffle(records)
        for factors in product(LANGUAGES, STYLES, range(2), range(2)):
            swap = factors[2]
            view = [(4 - time if swap and name == target else time, name, box)
                    for time, name, box in records]
            rows.append(make_view(tokenizer, family, frame, target, view, factors, choices))
    validate(rows)
    return rows


def validate(rows):
    endpoint = {row["token"]["ids"][-1] for row in rows}
    if len(endpoint) != 1 or len({row["case_id"] for row in rows}) != len(rows):
        raise ValueError("expected one common query token and unique case IDs")
    by_cell = {(r["family"], *r["factors"]): r for r in rows}
    for row in rows:
        language, style, swap, passive = row["factors"]
        other = by_cell[row["family"], language, style, 1 - swap, passive]
        if row["gold"] == other["gold"] or row["target_source"] == other["target_source"]:
            raise ValueError("timestamp swap must reverse both target source and answer")
        if row["records"][row["target_source"]][0] != 3:
            raise ValueError("gold source is not the latest target record")
        span = sorted(i for region in row["regions"].values() for i in region)
        if span != list(range(len(row["token"]["ids"]))):
            raise ValueError("source groups must partition the actual prefix")
