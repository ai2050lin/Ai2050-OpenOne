"""Frozen bilingual word-end H34 deletion and native U14531 activation exchange."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import unicodedata

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p/"deploy/storage_policy.json").is_file())
sys.path[:0] = [str(ROOT), str(ROOT/"tests/gpt5"), str(ROOT/"tests/glm5")]
from deploy.storage_policy import check_write, checked_dir
from deploy.test_archive_client import runtime_identity, save
from shared.dist_protocol.test_archive import canonical, digest, file_sha
from bilingual_color_b0_components import bf, f64, geometry, report
from bilingual_color_hidden_geometry import BATCH, MODEL, PRIOR, SNAPSHOT, TOKENIZER_SHA, WIDTH, read

OUT = ROOT/"tests/gpt5/result/b0_h34_u14531_color_relay_v1"
PARENT = ROOT/"tests/gpt5/result/routine-work/run-8xemnkpq"
FRAMES = {"en": ("The page says: ", "This entry contains: "), "zh": ("这一行写着：", "清单上记着：")}
HEAD, UNIT, NCONTROL, TIMEOUT = 34, 14531, 4, 30*60
SEED, BOOT, ALPHA = 371201, 3999, .05/12
SOURCE = "https://www.w3.org/TR/css-color-4/#named-colors"
COLORS = {
    "en": ("aubergine|champagne|cinnamon|wheat|ocher|ochre|buff|bisque|marigold|apricot|chestnut|"
           "mahogany|mushroom|chocolate|lemon|olive drab|cornflower|honeydew|seashell|snow|azure|"
           "lavender blush|alice blue|ghost white|old lace|floral white|mint cream|slate grey|"
           "sandy brown|indian red|burlywood|gainsboro|papaya whip|misty rose|antique white|blanched almond|"
           "lemon chiffon|pale goldenrod|navajo white|spring green|sea green|lawn green|forest green|"
           "steel blue|cadet blue|dodger blue|sky blue|powder blue|royal blue|midnight blue|navy blue|"
           "deep pink|hot pink|light salmon|pale turquoise|rosy brown|saddle brown|firebrick|sienna|"
           "plum|orchid|thistle|salmon|seafoam|pewter|sandstone|eggshell|saffron|flax|cerulean|amethyst|"
           "porcelain|graphite|terracotta|bronze|rust|copper|brass|charcoal|heather|mulberry|cerise|"
           "burnt umber|burnt sienna|indigo blue|ink blue|baby blue|peacock blue|bottle green|"
           "blush pink|dusty rose|wine red|brick red|blood red|candy pink|honey gold|mustard yellow|"
           "ash grey|smoke grey|steel grey|dove grey|pitch black|jet black|off white|chalk white"),
    "zh": ("靛蓝|宝石蓝|天蓝|水蓝|钴蓝|粉蓝|松石蓝|鸢尾蓝|孔雀蓝|霁蓝|群青|碧青|湖青|石青|豆青|艾绿|"
           "铜绿|竹绿|苔绿|青绿|松绿|柳绿|草青|青翠|玉绿|深红|浅红|暗红|砖红|朱砂红|番茄红|松花黄|"
           "桔黄|蜜蜡黄|土金|玫瑰红|胭红|珊瑚红|石榴红|樱桃红|葡萄紫|葡萄褐|灰紫|丁香紫|紫罗兰|葡萄酒红|"
           "大红|酒红|正红|粉红|绛红|猩红|橙红|柿红|橘红|血红|金黄|嫩黄|焦黄|淡黄|蜡黄|藤黄|杏红|"
           "茶褐|茶棕|米黄|驼色|土褐|棕黄|棕红|浅棕|深棕|红棕|黑褐|黑棕|灰白|青灰|蓝灰|铅灰|亮灰|"
           "浅灰|深灰|水绿|黛绿|黛蓝|海蓝|冰蓝|淡蓝|藏蓝|浅蓝|湛蓝|青黛|苍青|玄青|玄黑|乌蓝|"
           "米灰|米杏|暖白|冷白|瓷白|奶白|奶黄|嫩绿|翠绿|苍绿|深绿|军绿|幽绿|鲜绿|豆绿|玉白|"
           "蟹壳青|松石绿|象牙黄|杏子灰|珍珠灰|乳黄色|雾霾蓝|浅粉|豆沙红|玫红色|肉粉|玫紫|浅紫|绛紫"),
}
EN_COLOR_PARTS = set((
    "red orange yellow green blue purple pink brown black white gray grey color colour colorful colourless "
    "colourful colorless hue tint dye pigment spectrum chroma rainbow crimson violet golden silver bronze "
    "raven mauve burgundy turquoise teal turquoise saffron canary ocher ochre beige scarlet fuchsia azure "
    "lavender jade maroon magenta khaki auburn cyan apricot emerald ivory lilac tangerine indigo colouration"
).split())
ZH_COLOR_CHARS = set("红橙黄绿蓝紫粉棕黑白灰青褐赤黛绯赭朱色彩碧翠绛")


def normalized(word):
    return unicodedata.normalize("NFKC", word).casefold().strip()


def exposed_words(old, static):
    words = {lang: {normalized(v["word"]) for f in groups for v in f["entries"]}
             for lang, groups in old["languages"].items()}
    for pane in static["formats"].values():
        for target in pane["targets"]:
            words["en"].update(normalized(v["word"]) for v in [target, *target["controls"]])
        words["en"].update(normalized(v["word"]) for v in pane["background"])
    return words


def token_rows(tok, lang, word):
    result = []
    for prefix in FRAMES[lang]:
        full = tok.encode(prefix + word, add_special_tokens=False)
        positions = [i for i, (a, b) in enumerate(full.offsets) if b > len(prefix)]
        if not 1 <= len(positions) <= 5 or positions != list(range(positions[0], len(full.ids))):
            return None
        if any(full.offsets[i][0] < len(prefix) - (lang == "en") for i in positions):
            return None
        result.append({"text": prefix + word, "ids": full.ids, "word_positions": positions})
    return result


def shape(entry):
    return tuple(tuple(f["word_positions"]) for f in entry["frames"])


def prepare_language(tok, lang, exposed):
    from wordfreq import top_n_list, zipf_frequency

    colors = sorted(set(COLORS[lang].split("|")))
    excluded, targets = {}, {}
    for word in colors:
        frames = token_rows(tok, lang, word)
        frequency = zipf_frequency(word, lang)
        if normalized(word) in exposed:
            excluded[word] = "prior_word"
            continue
        if not frames or not frequency or (lang == "en" and " " in word):
            excluded[word] = "token_span_frequency_or_orthographic_word"
            continue
        targets[word] = {"word": word, "frames": frames, "zipf": frequency}
    shapes = {shape(row) for row in targets.values()}
    blocked = set(colors) | exposed
    pools = {}
    for word in top_n_list(lang, 200000):
        if word in blocked or normalized(word) != word:
            continue
        if lang == "en":
            if not re.fullmatch("[a-z]{2,17}", word) or any(word.startswith(s) for s in EN_COLOR_PARTS if len(s) >= 4):
                continue
        elif not re.fullmatch("[\u4e00-\u9fff]{1,4}", word) or set(word) & ZH_COLOR_CHARS:
            continue
        frames = token_rows(tok, lang, word)
        if frames:
            entry = {"word": word, "frames": frames}
            key = shape(entry)
            if key in shapes:
                entry["zipf"] = zipf_frequency(word, lang)
                pools.setdefault(key, []).append(entry)
    options = {}
    for word, entry in targets.items():
        candidates = [v for v in pools.get(shape(entry), ()) if abs(v["zipf"]-entry["zipf"]) <= .45
                      and abs(len(v["word"])-len(word)) <= (2 if lang == "en" else 0)
                      and (lang == "en" or not set(word) & set(v["word"]))]
        options[word] = sorted(candidates, key=lambda v: (abs(v["zipf"]-entry["zipf"]),
                                                        abs(len(v["word"])-len(word)), v["word"]))
    used = set()
    families = []
    for word in sorted(options, key=lambda w: (len(options[w]), w)):
        matches = [v for v in options[word] if v["word"] not in used][:NCONTROL]
        if len(matches) != NCONTROL:
            excluded[word] = f"unmatched:{len(options[word])}"
            continue
        used.update(v["word"] for v in matches)
        families.append({"entries": [targets[word], *matches]})
    family_words = {normalized(e["word"]) for f in families for e in f["entries"]}
    if len(families) < 20 or family_words & exposed or len(family_words) != len(families)*(NCONTROL+1):
        raise ValueError(f"{lang}: frozen lexical admission failed ({len(families)} families): {excluded}")
    return sorted(families, key=lambda f: f["entries"][0]["word"]), excluded


def nearest_energy(energies, target, excluded):
    distance = np.abs(np.log(np.maximum(energies, 1e-20))-np.log(energies[target]))
    distance[list(excluded | {target})] = np.inf
    i = int(distance.argmin())
    return {"index": i, "discovery_rms_ratio": float(np.sqrt(energies[i]/energies[target]))}


def prepare():
    from tokenizers import Tokenizer

    out = checked_dir(OUT, 128*2**20, operation="冻结 H34 U14531 留出材料")
    tempfile.tempdir = str(checked_dir(ROOT/"tests/gpt5_temp/h34-u14531-match", 32*2**20))
    receipt = read(out/"parent-receipt.json")
    search = read(out/"centre-search.json")
    if not receipt["readback_verified"] or not search:
        raise ValueError("Verify the trusted-centre lookup and prior archive first")
    originals = {a["name"]: a["sha256"] for a in receipt["artifacts"] if a["availability"] == "uploaded"}
    for name in ("questions.json", "ranking-en.npz", "ranking-zh.npz"):
        if file_sha(PARENT/name) != originals[name]:
            raise ValueError(f"Prior archive mismatch: {name}")
    old, static = read(PARENT/"questions.json"), read(PRIOR)
    exposed = exposed_words(old, static)
    if file_sha(MODEL/"tokenizer.json") != TOKENIZER_SHA:
        raise ValueError("Tokenizer changed")
    tok = Tokenizer.from_file(str(MODEL/"tokenizer.json"))
    data = {"schema": "b0_h34_u14531_materials.v1", "languages": {}, "excluded": {}, "controls": {},
            "identity": old["identity"], "prefixes": FRAMES, "snapshot": SNAPSHOT, "tokenizer": TOKENIZER_SHA,
            "prior_run": receipt["run_id"], "prior_receipt": receipt["receipt_sha256"],
            "prior_static_words_sha256": file_sha(PRIOR), "search_sha256": file_sha(out/"centre-search.json"),
            "previous_unique_words": {lang: len(words) for lang, words in exposed.items()},
            "colors_source": {"en": f"Curated spellings of color names with some names from {SOURCE}",
                              "zh": "Curated written Mandarin color names"}}
    for lang in FRAMES:
        with np.load(PARENT/f"ranking-{lang}.npz", allow_pickle=False) as ranks:
            data["controls"][lang] = {
                "head": nearest_energy(ranks["head_rms_squared"], HEAD, {5, 11, 17, 32}),
                "unit": nearest_energy(ranks["mlp_rms_squared"], UNIT, {4482}),
            }
        data["languages"][lang], data["excluded"][lang] = prepare_language(tok, lang, exposed[lang])
        print(f"Frozen {lang}: {len(data['languages'][lang])} unseen color families, "
              f"{len(data['excluded'][lang])} excluded; {data['controls'][lang]}", flush=True)
    material = out/"questions.json"
    save(material, data)
    code, inputs = file_sha(Path(__file__)), file_sha(material)
    dependencies = {name: file_sha(ROOT/name) for name in (
        "tests/gpt5/bilingual_color_b0_components.py", "tests/gpt5/bilingual_color_hidden_geometry.py",
        "tests/gpt5/color_word_embedding_geometry.py", "tests/gpt5/c022_bounded_bf16_reader.py",
        "tests/glm5/kv_bf_q14.py", "tests/glm5/long_color_binding.py")}
    count = sum(2*len(rows)*(NCONTROL+1) for rows in data["languages"].values())
    plan = {
        "schema": "research_test_plan.v1", "kind": "real",
        "title": "Qwen3-14B B0 H34→U14531 双语新词消融与双向单元恢复",
        "objective": "验证单头对新中英文色词相似度差的贡献、它对 U14531 的写入耦合、以及单元是否中介该色词几何效应。",
        "principle": "新词族与二个新中性前缀，词末读出。头写入清零后原生重算 RMSNorm 与 MLP，交叉置换 U14531 的 BF16 激活。",
        "hypothesis": "两个语言都显示独立头效应，U14531 超过等剂量匹配头的激活变化，并在关头时可恢复部分几何效应。",
        "alternatives": "公共方向与词形，共线写入、残差剂量、RMSNorm 总范数、非线性余弦、干预脱离自然分布、并行路径。",
        "criteria": ("同剂量头的实际词末残差 L2 误差在所有非零目标剂量上须小于 10%，精确零剂量须为零。"
                     "每语种六项冻结对比：关头损失、关头胜等剂量头、U14531 激活变化胜等剂量头、原生恢复、"
                     "恢复胜等剂量匹配单元方向、反向钳制损失。每项须两句式均正且按词族配对自举 1-.05/12 区间下界正。"
                     "双语共享几何中介要求两语六项全过门。原生差值、转移与交互可分别报告。"),
        "domains": ["KN"], "family_ids": ["bilingual-color-hidden-geometry", "b0-color-write-decomposition", "h34-u14531-color-relay"],
        "entrypoint_sha256": code, "execution_args": [],
        "dataset": {"id": "qwen14-b0-h34-u14531-new-color-words", "revision": "v1", "content_sha256": inputs,
                    "questions_file_sha256": inputs, "split_manifest_sha256": digest(data["languages"]), "case_count": count,
                    "exposure": "全体用于冻结候选检验。英文与两次原材料、中文与原双语材料的所有配对词无整词重叠。可能共用词元或词根。"},
        "acquisition": {"model_id": "Qwen3-14B", "model_snapshot": SNAPSHOT, "tokenizer_sha256": TOKENIZER_SHA,
                        "inputs_sha256": inputs, "entrypoint_sha256": code, "questions_file_sha256": inputs,
                        "code_sha256": digest({"code": code, "dependencies": dependencies}),
                        "environment_sha256": digest(runtime_identity()), "precision": "native CUDA BF16; dose matching FP32/FP64; scores FP64",
                        "seed": SEED, "generation": {"script_args": [], "steps": 0, "batch": BATCH},
                        "capture": {"layers": [0, 1], "readouts": ["last token of the target word"],
                                    "boundary": "post-O residual, U14531 gate/up/activation, final B0 residual"}},
        "analysis": {"method_version": "b0-h34-u14531-color-relay.v1", "code_sha256": code, "scoring_sha256": code,
                     "selection": {"helpers": dependencies, "head": HEAD, "unit": UNIT, "controls": data["controls"],
                                   "bootstrap": BOOT, "alpha": ALPHA, "gpu_budget_minutes": TIMEOUT//60},
                     "required_artifact_roles": ["results", "case_results", "native_field", "reproducibility"]},
    }
    save(out/"plan.json", plan)
    print(f"Frozen {count} sequences without loading model weights", flush=True)


def gather_batch(model, layer, items, matched, sham):
    import torch

    width = max(len(item["ids"]) for item in items)
    padded = [item["ids"]+[model.tok.pad_token_id]*(width-len(item["ids"])) for item in items]
    ids = torch.as_tensor(padded, device="cuda")
    pos = torch.arange(width, device="cuda")[None].expand_as(ids)
    mask = torch.ones((width, width), dtype=torch.bool, device="cuda").tril()[None, None]
    end = (torch.arange(len(items), device="cuda"),
           torch.tensor([item["word_positions"][-1] for item in items], device="cuda"))
    x = model.decoder.embed_tokens(ids)
    q, k, v = model.qkv(layer, x, model.rope(x, pos))
    z = model.attention(layer, q, k, v, mask).reshape_as(x).contiguous()
    pre = x + layer.self_attn.o_proj(z)

    def without(head):
        edited = z.clone()
        edited[..., head*128:(head+1)*128] = 0
        return x + layer.self_attn.o_proj(edited)

    pre_off, pre_other = without(HEAD), without(matched)
    change = pre_other.float()-pre.float()
    head_dose = (pre_off.float()-pre.float()).norm(dim=-1, keepdim=True)
    other_dose = change.norm(dim=-1, keepdim=True)
    if torch.any((head_dose[end] > 0) & (other_dose[end] == 0)):
        raise ValueError("Matched head has a zero direction for a nonzero H34 edit")
    scale = head_dose/torch.where(other_dose > 0, other_dose, 1)
    pre_equal = (pre.float()+change*scale).to(pre.dtype)
    mlp = layer.mlp

    def feed(residual):
        norm = layer.post_attention_layernorm(residual)
        gate, up = mlp.gate_proj(norm), mlp.up_proj(norm)
        return gate[end][:, UNIT], up[end][:, UNIT], mlp.act_fn(gate)*up

    def exchange(activation, donor):
        edited = activation.clone()
        edited[end[0], end[1], UNIT] = donor[end[0], end[1], UNIT]
        return edited

    g, u, a = feed(pre)
    g_off, u_off, a_off = feed(pre_off)
    g_equal, u_equal, a_equal = feed(pre_equal)
    clean, off = pre+mlp.down_proj(a), pre_off+mlp.down_proj(a_off)
    equal = pre_equal+mlp.down_proj(a_equal)
    restore = pre_off+mlp.down_proj(exchange(a_off, a))
    reverse = pre+mlp.down_proj(exchange(a, a_off))
    if sham and not torch.equal(off, pre_off+mlp.down_proj(exchange(a_off, a_off))):
        raise ValueError("Sham exchange failed bitwise")
    result = {name: bf(value[end]) for name, value in {
        "embedding": x, "pre_clean": pre, "pre_off": pre_off, "pre_equal": pre_equal,
        "clean": clean, "off": off, "equal_head": equal, "restore": restore, "reverse": reverse,
    }.items()}
    for name, gate, up, activation in (("clean", g, u, a), ("off", g_off, u_off, a_off),
                                       ("equal_head", g_equal, u_equal, a_equal)):
        result[f"unit_{name}"] = bf(torch.stack([gate, up, activation[end][:, UNIT]], dim=-1))
    return result


def capture(data, out):
    import torch
    from c022_bounded_bf16_reader import bounded_engine
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    from long_color_binding import progress

    for item in data["identity"]:
        source = MODEL/item["path"]
        print(f"Snapshot verification: {source.name}", flush=True)
        if source.stat().st_size != item["bytes"] or file_sha(source) != item["sha256"]:
            raise ValueError(f"Checkpoint component changed: {source.name}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Native CUDA BF16 is required")
    torch.set_float32_matmul_precision("highest")
    files, by_language = [], {}
    with GpuLease(), torch.inference_mode():
        started = time.monotonic()
        model = bounded_engine(Engine)()
        try:
            torch.cuda.reset_peak_memory_stats()
            with model.block(0) as layer:
                for lang, families in data["languages"].items():
                    candidates = data["controls"][lang]
                    items = [row["frames"][f] for f in range(2) for family in families for row in family["entries"]]
                    progress(f"B0 H34 and U14531 native edits {lang}", 0, len(items), started, model)
                    batches = []
                    for first in range(0, len(items), BATCH):
                        rows = items[first:first+BATCH]
                        batches.append(gather_batch(model, layer, rows, candidates["head"]["index"], first == 0))
                        if first % (BATCH*15) == 0 or first+len(rows) == len(items):
                            progress(f"B0 H34 and U14531 native edits {lang}", first+len(rows), len(items), started, model)
                        if time.monotonic()-started >= TIMEOUT:
                            raise TimeoutError("Frozen GPU time budget exhausted")
                    native = {k: np.concatenate([b[k] for b in batches]).reshape(2, len(families), NCONTROL+1, -1)
                              for k in batches[0]}
                    native["control_unit_down_weight"] = bf(layer.mlp.down_proj.weight[:, candidates["unit"]["index"]])
                    name = f"native-b0-{lang}.npz"
                    np.savez_compressed(check_write(out/name, 120*2**20), **native)
                    files.append(name)
                    by_language[lang] = {"rows": len(items), "bits_dtype": "uint16 native BF16", "sham_bitwise": True}
            peak = {"allocated_bytes": torch.cuda.max_memory_allocated(), "reserved_bytes": torch.cuda.max_memory_reserved()}
        finally:
            model.close()
    save(out/"capture-audit.json", {"languages": by_language, "cuda": peak,
                                   "elapsed_seconds": time.monotonic()-started, "positions": "word_end"})
    return files


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def paired_families(x):
    groups = x.mean(axis=-1)
    n = groups.shape[-1]
    # Each row depends on one lexical family. Represent it in the prior pair bootstrap
    # by using the corresponding family value on every off-diagonal element in that row.
    pairs = np.broadcast_to(groups[..., None], (*groups.shape, n))
    return report(pairs, ~np.eye(n, dtype=bool), ALPHA)


def estimate(families, native):
    n = len(families)
    mask = ~np.eye(n, dtype=bool)
    bits = f64(native["unit_clean"])-f64(native["unit_off"])
    equal_bits = f64(native["unit_clean"])-f64(native["unit_equal_head"])
    head = f64(native["pre_off"])-f64(native["pre_clean"])
    equal_head = f64(native["pre_equal"])-f64(native["pre_clean"])
    dose = np.linalg.norm(head, axis=-1)
    matched_dose = np.linalg.norm(equal_head, axis=-1)
    relative = np.divide(np.abs(dose-matched_dose), dose, out=np.zeros_like(dose), where=dose > 0)
    dose_ok = bool((relative < .10).all() and (matched_dose[dose == 0] == 0).all())
    y = {k: f64(native[k]) for k in ("clean", "off", "equal_head", "restore", "reverse")}
    rescue_dose = np.linalg.norm(y["restore"]-y["off"], axis=-1)
    column = f64(native["control_unit_down_weight"])
    if np.linalg.norm(column) <= 0 or np.any((bits[..., 2] == 0) & (rescue_dose != 0)):
        raise ValueError("Missing matched unit direction or unexpected zero native rescue activation")
    y["equal_rescue"] = (y["off"] + column/np.linalg.norm(column)
                        * (np.sign(bits[..., 2])*rescue_dose)[..., None])
    doses = {"head_l2_rms": rms(dose), "equal_head_l2_rms": rms(matched_dose),
             "head_max_relative_error": float(relative.max()), "head_pass": dose_ok,
             "unit_rescue_l2_rms": rms(rescue_dose), "nonzero_unit_rescue": int(np.count_nonzero(rescue_dose)),
             "unit_dose_max_error": float(np.max(np.abs(np.linalg.norm(y["equal_rescue"]-y["off"], axis=-1)-rescue_dose)))}

    def matrix(x, centered=False):
        within, other = geometry(x, center=centered)
        return within-other

    scores = {name: matrix(v) for name, v in y.items()}
    raw = {name: report(value, mask) for name, value in scores.items()}
    contrast = {
        "head_loss": scores["clean"]-scores["off"],
        "head_specific": scores["equal_head"]-scores["off"],
        "unit_restore": scores["restore"]-scores["off"],
        "unit_restore_specific": scores["restore"]-scores["equal_rescue"],
        "unit_reverse_loss": scores["clean"]-scores["reverse"],
    }
    gates = {name: report(value, mask, ALPHA) for name, value in contrast.items()}
    gates["unit_response_specific"] = paired_families(bits[..., 2]**2-equal_bits[..., 2]**2)
    passed = {name: bool(value["ci"][0] > 0 and min(value["frames"]) > 0)
              for name, value in gates.items()}
    if not dose_ok:
        passed["head_specific"] = passed["unit_response_specific"] = False
    target_tokens = [set().union(*(set(f["ids"][i] for i in f["word_positions"]) for f in group["entries"][0]["frames"]))
                     for group in families]
    no_overlap = np.array([[not a & b for b in target_tokens] for a in target_tokens]) & mask
    centered = {name: matrix(v, True) for name, v in y.items()}
    diagnostics = {"head_loss_unshared_tokens": report(contrast["head_loss"], no_overlap) if no_overlap.any() else None,
                   "unshared_token_pair_fraction": float(no_overlap.sum()/mask.sum()),
                   "head_loss_centered": report(centered["clean"]-centered["off"], mask),
                   "restore_centered": report(centered["restore"]-centered["off"], mask),
                   "remaining_after_restore": report(scores["clean"]-scores["restore"], mask),
                   "factorial_interaction": report(contrast["unit_reverse_loss"]-contrast["unit_restore"], mask),
                   "head_loss_post_attention": report(matrix(f64(native["pre_clean"]))-matrix(f64(native["pre_off"])), mask)}
    responses = {"head_off_rms_gate_up_activation": [rms(bits[..., i]) for i in range(3)],
                 "equal_head_rms_gate_up_activation": [rms(equal_bits[..., i]) for i in range(3)],
                 "target_activation_change_mean": float(bits[..., 0, 2].mean()),
                 "control_activation_change_mean": float(bits[..., 1:, 2].mean()),
                 "target_activation_change_rms": rms(bits[..., 0, 2]),
                 "control_activation_change_rms": rms(bits[..., 1:, 2]),
                 "nonzero_activation_change": int(np.count_nonzero(bits[..., 2])),
                 "total": bits[..., 2].size}
    return {"n_families": n, "cases": bits[..., 2].size, "gaps": raw, "gates": gates, "passed": passed,
            "dose": doses, "unit_responses": responses, "diagnostics": diagnostics}


def score(data, out, files):
    results, cases = {}, []
    for lang, groups in data["languages"].items():
        print(f"Scoring {lang} lexical families", flush=True)
        with np.load(out/f"native-b0-{lang}.npz", allow_pickle=False) as native:
            results[lang] = estimate(groups, native)
            units = {k: f64(native[f"unit_{k}"]) for k in ("clean", "off", "equal_head")}
            for i, family in enumerate(groups):
                for j, entry in enumerate(family["entries"]):
                    for f, context in enumerate(entry["frames"]):
                        cases.append({"language": lang, "family": i, "frame": f, "slot": j, "is_color": j == 0,
                                      "word": entry["word"], "zipf": entry["zipf"], **context,
                                      "gate_up_activation_b0_u14531": {k: v[f, i, j].tolist() for k, v in units.items()}})
    save(out/"path-effects.json", results)
    check_write(out/"case_results.jsonl", len(cases)*1000).write_bytes(b"".join(canonical(row)+b"\n" for row in cases))
    save(out/"conclusion.json", {"model_snapshot": SNAPSHOT, "prior_run": data["prior_run"],
                                 "scope": "native B0 word-end geometry in new matched English and Mandarin lexical families",
                                 "cases": len(cases), "head": HEAD, "unit": UNIT,
                                 "consistent_bilingual_mediation": all(all(v["passed"].values()) for v in results.values()),
                                 "by_language": {k: {"n_families": v["n_families"], "passed": v["passed"],
                                      "contrasts": {g: z["mean"] for g, z in v["gates"].items()}} for k, v in results.items()}})
    save(out/"artifacts.json", {"schema": "research_test_files.v1", "files": [
        *[{"path": name, "role": "native_field", "retention": "important"} for name in files],
        *[{"path": name, "role": "reproducibility", "retention": "core"}
          for name in ("path-effects.json", "capture-audit.json", "centre-search.json", "parent-receipt.json")]]})


def run():
    out = checked_dir(os.environ["AI2050_TEST_WORK_DIR"], 512*2**20)
    path = Path(os.environ["AI2050_TEST_QUESTIONS"])
    plan = read(out.parent.parent/"routine"/out.name/"protocol.json")
    if file_sha(path) != plan["acquisition"]["inputs_sha256"]:
        raise ValueError("Frozen inputs changed")
    for name, expected in plan["analysis"]["selection"]["helpers"].items():
        if file_sha(ROOT/name) != expected:
            raise ValueError(f"Frozen helper changed: {name}")
    data = read(path)
    for name in ("centre-search.json", "parent-receipt.json"):
        save(out/name, read(OUT/name))
    score(data, out, capture(data, out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    prepare() if parser.parse_args().prepare else run()
