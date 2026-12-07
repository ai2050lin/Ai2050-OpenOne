import io, json, math
from statistics import NormalDist
N = NormalDist()
def zmax(n, f):
    e = n * f * f
    return (n * f - e) / math.sqrt(e * (1 - f * f))
def ceil_(n, target):
    lo, hi = 0.0, 0.999999
    for _ in range(100):
        mid = (lo + hi) / 2
        if zmax(n, mid) > target:
            lo = mid
        else:
            hi = mid
    return round(lo, 2)
out = {n: dict(z05=round(zmax(n, 0.5), 1), f8=ceil_(n, 8), f5=ceil_(n, 5)) for n in (98, 196, 390, 5000)}
out['n98'] = 9.9
out['power_d0125_n195'] = round(N.cdf(0.125 * math.sqrt(195) - 1.96), 3)
out['power_d025_n195'] = round(N.cdf(0.25 * math.sqrt(195) - 1.96), 3)
io.open(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_bplan_calc2.txt', 'w', encoding='utf-8').write(json.dumps(out, indent=1))
