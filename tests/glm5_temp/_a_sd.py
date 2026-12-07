import io, json, statistics as st, math
O = r'D:\AI2050\Ai2050-OpenOne\tests\gpt5\result\unaided_colour_layer_sparsity_v1'
rows = [json.loads(l) for l in io.open(O + r'\case_results.jsonl', encoding='utf-8')]
rep = {'base_example': rows[0]['base']}
out = []
for L in (27, 29, 30, 32, 34, 37):
    d = {}
    for a in ('mlp0', 'k78', 'k25', 'r78'):
        v = [r['arms'][a + '@' + str(L)][0] for r in rows]
        d[a] = dict(mean=round(st.mean(v), 3), sd=round(st.pstdev(v), 3))
    dd = [r['arms']['r78@' + str(L)][0] - r['arms']['k78@' + str(L)][0] for r in rows]
    d['sd_paired_r78_minus_k78'] = round(st.pstdev(dd), 3)
    out.append(dict(layer=L, **d))
rep['layers'] = out
io.open(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_a_sd.txt', 'w', encoding='utf-8').write(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
