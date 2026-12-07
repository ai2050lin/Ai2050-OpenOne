import io, json, math
from statistics import NormalDist
N = NormalDist()
out = {}
# two-proportion contrast for the colour asymmetry hypothesis (A-step observation: ~0.82 vs ~0.14)
def power2(n1, n2, p1, p2, alpha=0.05):
    za = N.inv_cdf(1 - alpha / 2)
    zb = N.inv_cdf(0.8)
    p = (n1 * p1 + n2 * p2) / (n1 + n2)
    zb_obs = abs(p1 - p2) / math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return dict(z=round(zb_obs, 2), power=round(N.cdf(zb_obs - za), 3))
out['contrast_73_102_d30'] = power2(73, 102, 0.50, 0.20)
out['contrast_73_102_d20'] = power2(73, 102, 0.40, 0.20)
out['contrast_73_102_d10'] = power2(73, 102, 0.30, 0.20)
# continuous paired endpoint: n = (za+zb)^2 SD^2 / delta^2
for sd in (1.0, 2.0):
    for d in (0.25, 0.5, 1.0):
        out['n_sd%s_d%s' % (sd, d)] = math.ceil(((N.inv_cdf(0.975) + N.inv_cdf(0.8)) ** 2) * sd * sd / (d * d))
io.open(r'D:\AI2050\Ai2050-OpenOne\tests\glm5_temp\_bplan_power2.txt', 'w', encoding='utf-8').write(json.dumps(out, indent=1))
