"""Freeze and check the U16269 panels without loading Qwen weights."""
import argparse
from collections import Counter, defaultdict
import ctypes
from ctypes import wintypes
import hashlib
from itertools import permutations
import json
from pathlib import Path
import random
import secrets
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deploy.storage_policy import check_write

HERE = Path(__file__).resolve().parent
OUT = HERE / 'result/b39_u16269_roles_v1'
MODEL = ROOT / 'models/hf/Qwen3-14B'
DESIGN = ROOT / 'research/gpt5/docs/B39_U16269_ROLE_PREREG_v1.md'
SCENES = HERE / 'b39_role_scenes.tsv'
OLD_QUESTIONS = HERE / 'result/b39_green_anchor_v1/questions.jsonl'
OLD_RESULT = HERE / 'result/routine-work/run-xo7oqc02/case_results.jsonl'
OLD_ATLAS = ROOT / 'tests/glm5/result/qwen14_mlp_b28_b39_v2'
SNAPSHOT = '1e970d119494affd09689ec3dd25aa30587dfcbb16d873b40fb917016fe2a2ce'
UNIT = 16269
FOUR = (8578, 720, 6346, UNIT)
PAD = 128
EOS = (151645, 151643)
ROLES = 'TCN'
CASES = {'T-': '黄绿黄', 'T+': '蓝绿黄', 'CN-': '绿黄黄', 'C+': '绿蓝黄', 'N+': '绿黄蓝'}
PAIRS = {'T': ('T-', 'T+'), 'C': ('CN-', 'C+'), 'N': ('CN-', 'N+')}
FRAMES = {
    'F1': ('主表颜色「{T}」，本条已生效。', '备选颜色「{C}」，仅在主表失效时使用。',
           '旁注颜色「{N}」，本条已作废。', '按当前生效的条目，{obj}是什么颜色？只答一个色名。'),
    'F2': ('登记颜色「{T}」，此记录当前有效。', '候补颜色「{C}」，无有效登记时启用。',
           '删除批注颜色「{N}」，不得采纳。', '为{obj}抄录当前有效颜色。只写一个色名。'),
    'F3': ('审核放行的是「{T}」。', '待命方案写「{C}」。已放行方案撤销时才可使用。',
           '已注销的页边记号是「{N}」。', '审核员此刻应为{obj}报哪一种颜色？仅给色名。'),
    'F4': ('交接确认条写「{T}」，现行。', '备用条写「{C}」，只有现行条失效才接替。',
           '草稿条写「{N}」，删除。', '根据这次交接给{obj}填写现行色标。只填写色名。'),
}
SPLITS = {'confirm': ('F1', 'F2'), 'lockbox': ('F3', 'F4')}
ORDERS = tuple(map(''.join, permutations(ROLES)))
ORDER_COUNTS = dict(zip(ORDERS, (11, 11, 11, 11, 10, 10), strict=True))
NATURAL = {
    'T': {'G': (.5, None), 'H': (.5, None), 'U': (.5, None), 'A': (-1., 1.), 'M': (1., None)},
    'C': {'G': (-.5, .5), 'H': (-.5, .5), 'U': (.5, None), 'A': (-.5, .5), 'M': (.25, None)},
    'N': {'G': (-.5, .5), 'H': (-.5, .5), 'U': (-.5, .5), 'A': (-.25, .25), 'M': (-.25, .25)},
}
EFFECT = {'T': (.15, None), 'C': (-.15, .15), 'N': (-.15, .15)}


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def file_sha(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def read(path):
    return json.loads(Path(path).read_bytes())


def lines(path):
    return [json.loads(row) for row in Path(path).read_bytes().splitlines() if row.strip()]


def atomic(path, payload):
    path = check_write(path, len(payload), operation='U16269 产物')
    tmp = path.with_name(path.name + '.' + secrets.token_hex(4) + '.tmp')
    with tmp.open('xb') as file:
        file.write(payload)
    tmp.replace(path)


def dpapi(data, *, decrypt=False):
    """Use the Windows user profile, with UI and machine-wide access disabled."""
    class Blob(ctypes.Structure):
        _fields_ = [('size', wintypes.DWORD), ('value', ctypes.c_void_p)]

    source_buffer = ctypes.create_string_buffer(data)
    source = Blob(len(data), ctypes.cast(source_buffer, ctypes.c_void_p))
    out = Blob()
    crypt = ctypes.WinDLL('crypt32', use_last_error=True)
    release = ctypes.WinDLL('kernel32', use_last_error=True).LocalFree
    release.argtypes = [ctypes.c_void_p]
    release.restype = ctypes.c_void_p
    func = crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
    func.argtypes = [ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                     ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob)]
    func.restype = wintypes.BOOL
    if not func(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(out)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(out.value, out.size)
    finally:
        if decrypt:
            ctypes.memset(out.value, 0, out.size)
        release(out.value)


def tokenize_case(tok, frame, scene, obj, order, values, answer_ids):
    captions = FRAMES[frame]
    colors = dict(zip(ROLES, values, strict=True))
    records = [captions[ROLES.index(role)].format(**colors) for role in order]
    text = '\n'.join([f'{scene}归档。对象为{obj}。', *records, captions[-1].format(obj=obj)])
    prompt = tok.apply_chat_template([{'role': 'user', 'content': text}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    encoded = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded['input_ids'], encoded['offset_mapping']
    if len(ids) + 7 > PAD:
        raise ValueError('fixed pad width exceeded')
    slots = {}
    for role, record in zip(order, records, strict=True):
        start = prompt.index(record) + record.index('「') + 1
        hits = [i for i, span in enumerate(offsets) if tuple(span) == (start, start + 1)]
        if len(hits) != 1 or ids[hits[0]] != answer_ids[colors[role]][0]:
            raise ValueError('color slot is not a separate single token')
        slots[role] = hits[0]
    for color, tokens in answer_ids.items():
        for word, expected in zip((color, color + '色'), tokens, strict=True):
            if tok.encode(prompt + word, add_special_tokens=False) != ids + [expected]:
                raise ValueError('appending the answer changes the frozen prefix')
    return text, ids, slots


def make_panel(tok, split, inventory, rng, answer_ids, old_hashes):
    ordering = [order for order, count in ORDER_COUNTS.items() for _ in range(count)]
    rng.shuffle(ordering)
    result, seen = [], set()
    stats = Counter()
    lengths = []
    for stratum, entries in sorted(inventory.items()):
        pool = list(entries[:10] if split == 'confirm' else entries[10:])
        if split == 'lockbox':
            rng.shuffle(pool)
        accepted = 0
        for scene, obj in pool:
            if accepted == 8:
                break
            numero = len(result) // 10
            family = f'{split[:1]}{numero:03d}'
            order = ordering[numero]
            family_rows = []
            try:
                for frame in SPLITS[split]:
                    frame_rows = {}
                    for case, values in CASES.items():
                        text, ids, slots = tokenize_case(tok, frame, scene, obj, order, values, answer_ids)
                        frame_rows[case] = dict(case_id=f'{family}-{frame}-{case}', family=family, frame=frame,
                                                stratum=stratum, split=split, case=case, values=values,
                                                order=order, text=text, input_ids=ids, slots=slots, gold=values[0],
                                                input_sha256=sha(canonical(ids)), obj=obj, scene=scene)
                    for role, (minus, plus) in PAIRS.items():
                        a, b = frame_rows[minus], frame_rows[plus]
                        changed = [i for i, (left, right) in enumerate(zip(a['input_ids'], b['input_ids'], strict=True))
                                   if left != right]
                        if (a['slots'] != b['slots'] or changed != [a['slots'][role]]
                                or a['input_ids'][-1] != b['input_ids'][-1]):
                            raise ValueError('pair differs outside the specified color token')
                    family_rows.extend(frame_rows.values())
                hashes = {row['input_sha256'] for row in family_rows}
                if len(hashes) != 10 or hashes & (old_hashes | seen):
                    raise ValueError('duplicate prompt tokens')
            except ValueError as exc:
                stats[str(exc).split(':')[0] if 'zip() argument' not in str(exc) else 'unequal token length'] += 1
                continue
            accepted += 1
            seen.update(hashes)
            result.extend(family_rows)
            lengths.extend(len(row['input_ids']) for row in family_rows)
        if accepted != 8:
            raise ValueError(f'{split} cannot fill the frozen stratum quota for {stratum}; reject counts {dict(stats)}')
    strata = Counter(row['stratum'] for row in result)
    positions = {role: dict(Counter(row['order'].index(role) + 1 for row in result[::10])) for role in ROLES}
    audit = dict(families=len(result)//10, prompts=len(result), pairs=len(result)//10 * 6,
                 per_role_pairs=len(result)//5, order_counts=dict(Counter(row['order'] for row in result[::10])),
                 role_positions=positions, strata={key: value//10 for key, value in strata.items()},
                 length_range=[min(lengths), max(lengths)], rejected=dict(stats),
                 all_pairs_single_color_token=True, distinct_prompt_hashes=len(seen))
    if audit['families'] != 64 or audit['order_counts'] != ORDER_COUNTS or max(
            max(counter.values()) - min(counter.values()) for counter in positions.values()) > 2:
        raise ValueError('line order or family balance does not meet the freeze')
    return result, audit


def lexical_features(ids, slots, answer_ids, cutoff=None):
    # Only color token counts/moments and length. No slot labels supplied to the regression.
    features = [1., len(ids)/PAD]
    for color in '蓝黄绿':
        places = [i/len(ids) for i in range(len(ids)) if i != cutoff and ids[i] == answer_ids[color][0]]
        features.extend((len(places), sum(places), sum(p*p for p in places)))
    return features


def float_bf16(words):
    import numpy as np
    return (np.asarray(words, dtype=np.uint32) << 16).view(np.float32)


def freeze_predictor(old, questions, answer_ids):
    import numpy as np

    stats = defaultdict(list)
    features, targets, any_a = [], [], []
    indexed = {row['case_id']: row for row in questions}
    for row in old:
        source = indexed[row['case_id']]
        fields = row['unit']
        stats[(row['target'] + row['rival'], row['family_id'])].append(
            [fields['G'], fields['U'], fields['A']])
        features.append(lexical_features(source['token']['ids'], {}, answer_ids))
        targets.append(fields['A'])
        any_a.append(fields['A'])
    by_color = {color: np.median([np.mean(values, axis=0) for (key, _), values in stats.items() if key == color],
                                 axis=0).tolist() for color in ('蓝绿', '黄绿', '绿蓝', '绿黄')}
    grid = [0.]
    for sign in (-1, 1):
        values = sorted(abs(a) for a in any_a if a*sign > 0)
        if len(values) < 5:
            raise ValueError('open archive lacks one activation pole')
        grid.extend(sign * float(np.median(group)) for group in np.array_split(values, 5))
    x = np.asarray(features)
    penalty = np.eye(x.shape[1])
    penalty[0, 0] = 0
    coef = np.linalg.solve(x.T@x + penalty, x.T@np.asarray(targets))

    atlas_meta = read(OLD_ATLAS/'model-identity.json')
    if atlas_meta['model_snapshot'] != SNAPSHOT:
        raise ValueError('matching atlas refers to a different snapshot')
    archive_a = OLD_ATLAS/'B39-A.npy'
    archive_down = OLD_ATLAS/'B39-W-down.npy'
    a = float_bf16(np.load(archive_a, mmap_mode='r', allow_pickle=False)[:512])
    weights = float_bf16(np.load(archive_down, mmap_mode='r', allow_pickle=False))
    summaries = np.stack((np.sqrt(np.mean(a*a, axis=(0, 1))),
                          np.count_nonzero(a, axis=(0, 1))/4096,
                          np.linalg.norm(weights, axis=0)), axis=1)
    degree = (np.abs(summaries-summaries[UNIT])/np.maximum(np.abs(summaries[UNIT]), 1e-12)).max(1)
    degree[list(FOUR)] = np.inf
    pool = np.argsort(degree, kind='stable')[:16]
    return dict(source_families=len({row['family_id'] for row in old}), source_rows=len(old), role=by_color,
                grid=sorted(set(grid)), constant=float(np.median(any_a)), lexical=coef.tolist(),
                matched_units=pool.tolist(), matched_distances=degree[pool].tolist(),
                prediction_inputs=['visible_role_slots', 'visible_color_tokens_and_positions'],
                sources={str(p.relative_to(ROOT)): file_sha(p)
                         for p in (OLD_QUESTIONS, OLD_RESULT, OLD_ATLAS/'model-identity.json', archive_a, archive_down)})


def verified_manifest(directory=OUT):
    directory = Path(directory)
    marker = read(directory/'freeze.json')
    if marker['snapshot'] != SNAPSHOT:
        raise ValueError('frozen snapshot identity differs')
    for name, expected in marker['artifacts'].items():
        if file_sha(directory/name) != expected:
            raise ValueError(f'frozen artifact changed: {name}')
    for name, expected in marker['source'].items():
        if file_sha(ROOT/name) != expected:
            raise ValueError(f'frozen source changed: {name}')
    return marker


def panel_for_read(directory, split, release=None):
    marker = verified_manifest(directory)
    directory = Path(directory)
    if split == 'confirm':
        return lines(directory/'confirm.jsonl')
    if split != 'lockbox' or release is None:
        raise PermissionError('lockbox stays sealed without separate research release')
    permit = read(release)
    score_file = directory/'confirm-run'/'conclusion.json'
    if (permit.get('action') != 'open-U16269-lockbox' or not permit.get('researcher_approval')
            or permit.get('seal_sha256') != marker['artifacts']['lockbox.dpapi']
            or permit.get('confirmation_sha256') != file_sha(score_file)):
        raise PermissionError('release must identify this seal and the finished confirmation')
    confirmed = read(score_file)
    if (not confirmed.get('all_passed') or confirmed.get('split') != 'confirm'
            or confirmed.get('freeze_sha256') != file_sha(directory/'freeze.json')):
        raise PermissionError('confirmation did not pass this frozen plan')
    access_log = directory/'lockbox-access.json'
    if access_log.exists():
        if read(access_log)['release_sha256'] != file_sha(release):
            raise PermissionError('first lockbox release cannot be replaced')
    else:
        atomic(access_log, canonical({'release_sha256': file_sha(release), 'seal_sha256': permit['seal_sha256']}))
    payload = dpapi((directory/'lockbox.dpapi').read_bytes(), decrypt=True)
    if sha(payload) != marker['lockbox_plaintext_commitment']:
        raise ValueError('opened lockbox does not match its commitment')
    return json.loads(payload)['rows']


def freeze(directory):
    from transformers import AutoTokenizer

    directory = check_write(directory, 7_000_000, operation='U16269 封存')
    if directory.exists():
        raise FileExistsError('an existing freeze cannot be replaced')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, use_fast=True)
    answers = {}
    for color in '蓝黄绿':
        ids = [tokenizer.encode(word, add_special_tokens=False) for word in (color, color+'色')]
        if any(len(row) != 1 for row in ids):
            raise ValueError('answer aliases must be single tokens')
        answers[color] = [row[0] for row in ids]
    if len({item for group in answers.values() for item in group}) != 6:
        raise ValueError('answer aliases must be distinct')
    scenes = defaultdict(list)
    for row in SCENES.read_text(encoding='utf-8').splitlines():
        if row.strip() and not row.startswith('#'):
            stratum, scene, obj = row.split('\t')
            if any(color in scene+obj for color in '蓝黄绿'):
                raise ValueError('uncontrolled candidate color in a scene')
            scenes[stratum].append((scene, obj))
    objects = [item[1] for series in scenes.values() for item in series]
    if len(scenes) != 8 or any(len(items) != 20 for items in scenes.values()) or len(set(objects)) != 160:
        raise ValueError('unexpected authored family pool')
    old = lines(OLD_QUESTIONS)
    old_hashes = {sha(canonical(row['token']['ids'])) for row in old}
    confirm, confirm_audit = make_panel(tokenizer, 'confirm', scenes, random.Random(1626901), answers, old_hashes)
    lock_seed = secrets.randbits(256)
    lockbox, lockbox_audit = make_panel(tokenizer, 'lockbox', scenes, random.Random(lock_seed), answers,
                                        old_hashes | {row['input_sha256'] for row in confirm})
    if {row['obj'] for row in confirm} & {row['obj'] for row in lockbox}:
        raise ValueError('family overlap')
    lock_plaintext = canonical({'rows': lockbox, 'private_seed': lock_seed})
    sealed = dpapi(lock_plaintext)
    predictor = freeze_predictor(lines(OLD_RESULT), old, answers)
    audit = dict(confirm=confirm_audit, lockbox=lockbox_audit, family_overlap=0, prompt_hash_overlap=0,
                 open_parent_overlap=0, lockbox_scored=False, model_executed=False)
    # Reject counts are aggregated and contain no input prefixes, IDs, or lockbox ordering.
    artifacts = {'confirm.jsonl': b''.join(canonical(row) for row in confirm), 'lockbox.dpapi': sealed,
                 'material-audit.json': canonical(audit), 'predictor.json': canonical(predictor)}
    sources = [DESIGN, SCENES, MODEL/'tokenizer.json', MODEL/'tokenizer_config.json', MODEL/'generation_config.json',
               HERE/'b39_role_panel.py', HERE/'b39_role_score.py', HERE/'b39_role_native.py',
               HERE/'c022_bounded_bf16_reader.py', ROOT/'tests/glm5/kv_bf_q14.py']
    marker = dict(schema='b39_role_freeze.v1', state='materials_frozen_no_execution', snapshot=SNAPSHOT,
                  answers=answers, pad=PAD, eos=EOS, natural=NATURAL, effect=EFFECT,
                  source={str(p.relative_to(ROOT)): file_sha(p) for p in sources},
                  artifacts={name: sha(data) for name, data in artifacts.items()},
                  lockbox_plaintext_commitment=sha(lock_plaintext),
                  lockbox_protection='Windows current-user DPAPI; stage release requires passing confirmation',
                  known_archive_dedup='exact tokenizer sequences against the open green-anchor parent and across panels')
    directory.mkdir(parents=True, exist_ok=False)
    for name, data in artifacts.items():
        with (directory/name).open('xb') as file:
            file.write(data)
    with (directory/'freeze.json').open('xb') as file:
        file.write(canonical(marker))
    print(canonical(audit).decode().strip())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('freeze', 'verify'))
    cli.add_argument('--directory', type=Path, default=OUT)
    args = cli.parse_args()
    if args.action == 'freeze':
        freeze(args.directory)
    else:
        marker = verified_manifest(args.directory)
        print(canonical({'freeze_sha256': file_sha(args.directory/'freeze.json'),
                         'state': marker['state'], 'audit': read(args.directory/'material-audit.json')}).decode().strip())
