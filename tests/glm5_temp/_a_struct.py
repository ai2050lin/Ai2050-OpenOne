import io, json, re, statistics as st, math
from statistics import NormalDist
O = r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\unaided_colour_layer_sparsity_v1'
names = json.load(io.open(O + r'\arm-names.json', encoding='utf-8'))
rows = [json.loads(l) for l in io.open(O + r'\case_results.jsonl', encoding='utf-8')]
rep = {'n_names': len(names), 'names_head': names[:14], 'row_keys': sorted(rows[0].keys())}
# find nested per-arm payload
def find(d, depth=0):
    for k, v in d.items():
        if isinstance(v, dict) and len(v) > 50:
            return k, list(v.items())[:2]
    return None
rep['nested'] = find(rows[0])
io.open(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_a_struct.txt', 'w', encoding='utf-8').write(json.dumps(rep, ensure_ascii=False, indent=1, default=str)[:4000])
