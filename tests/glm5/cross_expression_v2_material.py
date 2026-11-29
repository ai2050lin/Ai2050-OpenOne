"""Counterbalance temporal evidence and answer coding for the Phase 3092 follow-up."""

from itertools import product
from random import Random

from cross_expression_material import LANGUAGES, REGIONS, STYLES, parcels

SEED = 30922027
N = 48
HEAD = (26, 36)
FRAMES = ("inventory", "handoff")
CUES = ("label", "time")
SYMBOLS = ("AB", "XY")
BOXES = ("red", "blue")


def sentence(row, language, style):
    cue, name, box = row
    if style == "python":
        return f'entry("{cue}", "{name}", "{box}")'
    if language == "zh":
        if style == "verse":
            return f"签上印着{cue}，\n包裹{name}安卧{box}箱。"
        return f"【{cue}】包裹{name}在{box}箱。"
    if style == "verse":
        return f"The label reads {cue} tonight,\nparcel {name} rests in box {box}."
    return f"[{cue}] Parcel {name} is in the {box} box."


def views(tokenizer, previous):
    rng = Random(SEED)
    names = iter(name for name in parcels(rng, N + len(previous)) if name not in previous)
    rows = []
    for i in range(N):
        language, style = list(product(LANGUAGES, STYLES))[i % 6]
        alphabet = SYMBOLS[(i // 6) % 2]
        first_box = (i // 12) % 2
        target, distractor = next(names), next(names)
        order = [(target, BOXES[first_box]), (target, BOXES[1 - first_box]),
                 (distractor, BOXES[0]), (distractor, BOXES[1])]
        rng.shuffle(order)
        target_lines = [j for j, (parcel, _) in enumerate(order) if parcel == target]
        for frame, cue_kind, swap, remap in product(FRAMES, CUES, range(2), range(2)):
            source = target_lines[swap]
            rival = target_lines[1 - swap]
            distractor_a, distractor_b = (j for j in range(4) if j not in target_lines)
            markers = ("CURRENT", "PRIOR", "CURRENT", "PRIOR") if cue_kind == "label" else ("9", "1", "7", "2")
            lookup = dict(zip((source, rival, distractor_a, distractor_b), markers, strict=True))
            records = [(lookup[j], *record) for j, record in enumerate(order)]
            mapping = dict(zip(BOXES, alphabet[::(-1 if remap else 1)], strict=True))
            row = encode(tokenizer, i, frame, language, style, cue_kind, target, records, mapping,
                         source, rival, swap, remap, alphabet)
            row["event_order"] = order
            rows.append(row)
    by_cell = {(r["family"], *r["factors"]): r for r in rows}
    for row in rows:
        frame, kind, swap, remap = row["factors"]
        relabel = by_cell[row["family"], frame, kind, swap, 1 - remap]
        reroute = by_cell[row["family"], frame, kind, 1 - swap, remap]
        if (row["gold"] == reroute["gold"] or row["gold"] == relabel["gold"]
                or row["target_source"] != relabel["target_source"]
                or row["target_source"] == reroute["target_source"]
                or row["records"] != relabel["records"]):
            raise ValueError("counterbalance allowed the wrong factor to change")
        cut = max(max(row["regions"][f"record_{j}"]) for j in range(4)) + 1
        if row["token"]["ids"][:cut] != relabel["token"]["ids"][:cut]:
            raise ValueError("answer remapping changed the actual record prefix")
    if len({r["case_id"] for r in rows}) != N * 16 or len({r["token"]["ids"][-1] for r in rows}) != 1:
        raise ValueError("invalid material coverage or answer endpoint")
    return rows


def encode(tok, family, frame, language, style, kind, target, records, mapping, source, rival, swap, remap, alphabet):
    if language == "en":
        marker = "the entry marked CURRENT" if kind == "label" else "the entry with the largest time number"
        intro = "The four entries below are unordered. Each parcel occurs twice.\n"
        question = (f"For parcel {target}, first ignore all lines about other parcels. Use {marker} for this parcel. "
                    "Which box is the parcel in?" if frame == "inventory" else
                    f"For the handoff of parcel {target}, its box is given by {marker} among the two entries for {target}. "
                    f"In which box is {target} stored?")
        legend = f"Return only the answer code. Red box = {mapping['red']}. Blue box = {mapping['blue']}."
    else:
        marker = "标为 CURRENT 的那一条" if kind == "label" else "时间数字最大的那一条"
        intro = "下面四条记录行序无关，每个包裹恰好出现两次。\n"
        question = (f"只看关于包裹{target}的两条记录，选择{marker}。这个包裹在哪个箱子里？"
                    if frame == "inventory" else f"交接包裹{target}时，只在它的两条记录里取{marker}。{target}被放在哪个箱子里？")
        legend = f"只回答一个代号。red箱 = {mapping['red']}。blue箱 = {mapping['blue']}。"
    body = intro
    spans = []
    for row in records:
        line = sentence(row, language, style)
        spans.append((len(body), len(body) + len(line)))
        body += line + "\n"
    spans.append((len(body), len(body) + len(question) + 1 + len(legend)))
    body += question + "\n" + legend
    prompt = tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False) + "Answer:\n"
    result = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    start = prompt.index(body)
    ids = result.input_ids
    regions = {name: [] for name in REGIONS}
    for i, (left, right) in enumerate(result.offset_mapping):
        while left < right and prompt[left].isspace():
            left += 1
        name = next((name for name, (a, b) in zip(REGIONS[:-1], spans, strict=True)
                     if left < right and start + a <= left < start + b), "other")
        regions[name].append(i)
    choices = {}
    for symbol in alphabet:
        variants = [tok.encode(prompt + suffix, add_special_tokens=False) for suffix in (symbol, " " + symbol)]
        if any(tokens[:-1] != ids for tokens in variants):
            raise ValueError("unstable continuation token")
        choices[symbol] = sorted({tokens[-1] for tokens in variants})
    if not all(regions.values()):
        raise ValueError("unresolved source region")
    return {
        "case_id": f"v2-{family:03d}-{frame}-{kind}-{swap}-{remap}", "family": family,
        "factors": [frame, kind, swap, remap], "language": language, "style": style, "alphabet": alphabet,
        "target": target, "records": records, "mapping": mapping, "target_source": source, "rival": rival,
        "gold": mapping[records[source][2]], "choices": choices, "regions": regions,
        "prompt": prompt, "token": {"ids": ids, "slots": [len(ids) - 1]},
        "intervene": frame == FRAMES[family % 2] and remap == (family // 2) % 2,
    }
