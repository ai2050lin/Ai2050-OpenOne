"""Paired box identity, direct code, and supplied-box code material."""

from itertools import product
from random import Random

from cross_expression_v2_material import BOXES, SYMBOLS, sentence

SEED = 30932028
FAMILIES = 48
REGIONS = ("record_0", "record_1", "record_2", "record_3", "query", "legend", "given", "other")
LEVELS = ("label", "time")
PILOT_FRAMES = ("inventory", "handoff")
HOLDOUT_FRAMES = ("dispatch", "inspection")


def encode(tok, event, cue, swap, mode, remap, frame):
    language, style, alphabet = (event[k] for k in ("language", "style", "alphabet"))
    name, distractor = event["names"]
    order = event["order"]
    lines = [j for j, (parcel, _) in enumerate(order) if parcel == name]
    source, rival = lines[swap], lines[1 - swap]
    other = [j for j, (parcel, _) in enumerate(order) if parcel == distractor]
    flags = ("CURRENT", "PRIOR", "CURRENT", "PRIOR") if cue == "label" else ("9", "1", "7", "2")
    tags = dict(zip((source, rival, *other), flags, strict=True))
    records = [(tags[j], *row) for j, row in enumerate(order)]
    choices = BOXES if mode == "color" else tuple(alphabet)
    mapping = dict(zip(BOXES, alphabet[::-1] if remap else alphabet, strict=True))
    color = records[source][2]
    given = color if mode == "given" else next(x for x in BOXES if x != color) if mode == "foil" else None
    passive = frame in {"handoff", "inspection"}
    if language == "en":
        lead = {"inventory": "Unordered inventory", "handoff": "Handoff ledger, shown out of order",
                "dispatch": "Dispatch notes, shuffled", "inspection": "Inspection records in no particular order"}[frame]
        select = (f"For parcel {name}, use only its record marked CURRENT."
                  if cue == "label" else f"For parcel {name}, use only its record with the largest time number.")
        question = f"{select} In which box is the parcel stored?" if passive else f"{select} Which box holds this parcel?"
        instruction = {"color": "Reply with one English color word, red or blue.",
                       "direct": "Convert the box color to its code. Reply with the single code symbol.",
                       "given": "For the Code line, translate the color stated in the Box line using the legend.",
                       "foil": "For the Code line, translate the color stated in the Box line using the legend."}[mode]
        legend = f"Code legend: red = {mapping['red']}; blue = {mapping['blue']}."
    else:
        lead = {"inventory": "顺序打乱的库存", "handoff": "下列交接记录未按时间排列",
                "dispatch": "调度记录的行顺序已经打乱", "inspection": "下列巡检记录的行序不表示时序"}[frame]
        select = (f"在包裹{name}自己的两条记录中，只用标注 CURRENT 的记录。"
                  if cue == "label" else f"在包裹{name}自己的两条记录中，只用时间数字最大的记录。")
        question = f"{select}包裹被放在哪个箱子里？" if passive else f"{select}哪个箱子装着该包裹？"
        instruction = {"color": "只回答一个英文颜色词 red 或 blue。",
                       "direct": "把箱子的颜色按图例转换成代号，只输出一个代号。",
                       "given": "填写 Code 行时，只把 Box 行里给出的颜色按图例转换成代号。",
                       "foil": "填写 Code 行时，只把 Box 行里给出的颜色按图例转换成代号。"}[mode]
        legend = f"代号图例 red = {mapping['red']}，blue = {mapping['blue']}。"
    body = lead + ":\n"
    spans = {}
    for j, record in enumerate(records):
        line = sentence(record, language, style)
        spans[f"record_{j}"] = (len(body), len(body) + len(line))
        body += line + "\n"
    spans["query"] = (len(body), len(body) + len(question) + 1 + len(instruction))
    body += question + "\n" + instruction
    if mode != "color":
        spans["legend"] = (len(body) + 1, len(body) + 1 + len(legend))
        body += "\n" + legend
    prompt = tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    start = prompt.index(body)
    spans = {key: (start + a, start + b) for key, (a, b) in spans.items()}
    if given is not None:
        spans["given"] = (len(prompt), len(prompt) + len(f"Box: {given}"))
        prompt += f"Box: {given}\nCode:\n"
    else:
        prompt += "Answer:\n"
    result = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids = result.input_ids
    positions = {key: [] for key in REGIONS}
    for j, (left, right) in enumerate(result.offset_mapping):
        while left < right and prompt[left].isspace():
            left += 1
        region = next((key for key, (a, b) in spans.items() if left < right and a <= left < b), "other")
        positions[region].append(j)
    answers = {}
    for choice in choices:
        suffices = (choice, " " + choice)
        if mode == "color":
            suffices += (choice.title(), " " + choice.title(), choice.upper(), " " + choice.upper())
        variants = [tok.encode(prompt + suffix, add_special_tokens=False) for suffix in suffices]
        if any(v[:-1] != ids for v in variants):
            raise ValueError("answer suffix changed the causal input")
        answers[choice] = sorted({v[-1] for v in variants})
    if set(answers[choices[0]]) & set(answers[choices[1]]) or any(not positions[f"record_{j}"] for j in range(4)):
        raise ValueError("unresolved record boundaries or answer tokens")
    family = event["family"]
    selected = swap == (family // 4) % 2
    edit = ("source" if selected and (mode == "color" or mode == "direct" and remap == family % 2)
            else "map" if selected and mode == "given" else "")
    return {
        "case_id": f"v3-{family:04d}-{frame}-{cue}-{swap}-{mode}-{remap}",
        "family": family, "frame": frame, "cue": cue, "swap": swap, "mode": mode, "remap": remap,
        "language": language, "style": style, "alphabet": alphabet, "names": [name, distractor],
        "records": records, "target_source": source, "rival": rival, "color": color, "given": given, "mapping": mapping,
        "gold": color if mode == "color" else mapping[given or color], "labels": choices, "choices": answers,
        "prompt": prompt, "token": {"ids": ids, "slots": [len(ids) - 1]}, "regions": positions, "edit": edit,
    }


def events(count, excluded, first=0):
    rng = Random(SEED + first)
    used = set(excluded)
    for i in range(first, first + count):
        pair = []
        while len(pair) < 2:
            name = "".join(rng.choice("bcdfgkmnprstvwxz" if j % 2 == 0 else "aeiou") for j in range(6))
            if name not in used:
                used.add(name)
                pair.append(name)
        order = list(product(pair, BOXES))
        rng.shuffle(order)
        yield {"family": i, "names": pair, "order": order, "language": ("en", "zh")[i % 2],
               "style": ("report", "python")[(i // 2) % 2], "alphabet": SYMBOLS[(i // 4) % 2]}


def pilot(tok, excluded):
    data = []
    for event in events(FAMILIES, excluded):
        i = event["family"]
        frame = PILOT_FRAMES[(i // 8) % 2]
        for cue, swap in product(LEVELS, range(2)):
            for mode, remap in (("color", 0), ("direct", 0), ("direct", 1),
                                ("given", 0), ("given", 1), ("foil", i % 2)):
                data.append(encode(tok, event, cue, swap, mode, remap, frame))
    validate(data)
    return data


def validate(rows):
    unique = {(r["family"], r["cue"], r["swap"], r["mode"], r["remap"]): r for r in rows}
    if len(unique) != len(rows):
        raise ValueError("duplicate pilot views")
    for row in rows:
        family, cue, swap, mode, remap = (row[k] for k in ("family", "cue", "swap", "mode", "remap"))
        other = unique[family, cue, 1 - swap, mode, remap]
        if row["target_source"] == other["target_source"] or row["gold"] == other["gold"]:
            raise ValueError("source reversal must change the answer within a fixed mapping")
        if mode not in {"direct", "given"}:
            continue
        alt = unique[family, cue, swap, mode, 1 - remap]
        prefix = max(max(row["regions"][f"record_{j}"]) for j in range(4)) + 1
        if alt["token"]["ids"][:prefix] != row["token"]["ids"][:prefix] or row["gold"] == alt["gold"]:
            raise ValueError("answer remap changed the record prefix or failed to rotate the code")
        if row["edit"] == "map":
            a, b = row["token"]["ids"], alt["token"]["ids"]
            legend = row["regions"]["legend"]
            changed = {i for i, pair in enumerate(zip(a, b, strict=True)) if pair[0] != pair[1]}
            if not changed or legend != alt["regions"]["legend"] or not changed.issubset(legend):
                raise ValueError("native legend swap requires only answer-code token changes")
