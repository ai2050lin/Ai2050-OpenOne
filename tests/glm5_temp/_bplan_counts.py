import io, json, collections, os
O = r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\unaided_colour_layer_sparsity_v1'
rows = [json.loads(l) for l in io.open(O + r'\case_results.jsonl', encoding='utf-8')]
exp = collections.Counter(r['expected'] for r in rows if r.get('frame') in (0, 1, '0', '1', 'first'))
fam = collections.defaultdict(set)
for r in rows:
    fam[r['family_id']].add(r['expected'])
per_exp = collections.Counter(next(iter(v)) for v in fam.values())
win = collections.Counter(next(iter(v)) for v in [ {r['base']['winner'] for r in rows if r['family_id'] == f} for f in fam ])
H = ('brown', 'gray', 'orange'); Lw = ('green', 'white', 'yellow', 'black')
out = dict(n_rows=len(rows), objects=len(fam), frames=sorted({str(r['frame']) for r in rows}), splits=sorted({r['split'] for r in rows}),
           typical_colour_objects=dict(sorted(per_exp.items())), model_winner_objects=dict(sorted(win.items())),
           high_dep=sum(per_exp[c] for c in H), low_dep=sum(per_exp[c] for c in Lw),
           high_dep_by_winner=sum(win[c] for c in H), low_dep_by_winner=sum(win[c] for c in Lw),
           examples={r['expected']: r['noun'] for r in rows[::37]})
io.open(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_bplan_counts.txt', 'w', encoding='utf-8').write(json.dumps(out, ensure_ascii=False, indent=1))
