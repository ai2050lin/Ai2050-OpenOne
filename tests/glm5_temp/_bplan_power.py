import io, json, sys
sys.path.insert(0, r'D:\AI2050\Ai2050-OpenOne\tools')
import power_analysis as P
out = []
for n in (195, 130, 98, 65, 50, 30, 20):
    for pd in (0.10, 0.05, 0.03):
        # smallest detectable delta (in pt) with power >= 0.8 at this n, stepping 0.5pt
        d = 0.005
        while d < 0.60 and P.achieved_power(n, d, pd) < 0.8:
            d += 0.005
        out.append(dict(n=n, p_d=pd, n_required_10pt=P.n_required(0.10, pd), mde_pt=round(d * 100, 1), power_10pt=round(P.achieved_power(n, 0.10, pd), 3),
                        power_5pt=round(P.achieved_power(n, 0.05, pd), 3)))
io.open(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_bplan_power.txt', 'w', encoding='utf-8').write(json.dumps(out, ensure_ascii=False, indent=0))
