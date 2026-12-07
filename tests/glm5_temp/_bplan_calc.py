import io, json, importlib.util, sys, math
out = {}
# library availability for community detection (no model, no GPU)
for name in ('networkx', 'igraph', 'leidenalg', 'numpy', 'scipy', 'sklearn'):
    out['lib_' + name] = importlib.util.find_spec(name) is not None
# attainability ceiling of the frequency-corrected z score for a perfectly co-selected pair
# binomial variance: z = N f (1-f) / sqrt(N f^2 (1-f^2));  poisson variance: z = sqrt(N) (1-f)
def zmax(N, f, kind):
    e = N * f * f
    if kind == 'binomial':
        return (N * f - e) / math.sqrt(e * (1 - f * f)) if f < 1 else float('inf')
    return (N * f - e) / math.sqrt(e) if f < 1 else float('inf')
def f_ceiling(N, target, kind):
    lo, hi = 0.0, 0.999999
    if zmax(N, hi, kind) > target:
        return None
    for _ in range(80):
        mid = (lo + hi) / 2
        if zmax(N, mid, kind) > target:
            lo = mid
        else:
            hi = mid
    return round(lo, 4)
rows = []
for N in (196, 390, 1000, 5000, 10_000_000):
    rows.append(dict(N=N, zmax_f05_binomial=round(zmax(N, 0.5, 'binomial'), 2), zmax_f09_binomial=round(zmax(N, 0.9, 'binomial'), 2),
                     zmax_f02_binomial=round(zmax(N, 0.2, 'binomial'), 2), f_ceiling_z8_binomial=f_ceiling(N, 8, 'binomial'),
                     f_ceiling_z8_poisson=f_ceiling(N, 8, 'poisson'), f_ceiling_z5_binomial=f_ceiling(N, 5, 'binomial')))
out['ceiling'] = rows
io.open(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_bplan_calc.txt', 'w', encoding='utf-8').write(json.dumps(out, ensure_ascii=False, indent=1))
