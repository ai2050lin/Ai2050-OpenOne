import numpy as np, json, sys
from pathlib import Path
R=Path(r'D:\AI2050\Ai2050-OpenOne')
z=np.load(R/'tests/gpt5/result/unaided_colour_unit_parameter_swap_v2/donor-means.npz',allow_pickle=False)
out=[]
for k in z.files:
    a=z[k];out.append(f'{k} shape={a.shape} dtype={a.dtype}')
out.append('layers='+str(z['layers'].tolist()))
c=z['counts'];out.append('counts[0:12,:] ='+str(c.tolist()))
m=z['means'];out.append('means[0] shape='+str(m[0].shape))
out.append('protocol keys='+str(list(json.loads((R/'tests/gpt5/result/unaided_colour_unit_parameter_swap_v2/protocol.json').read_text(encoding='utf-8')).keys())))
(R/'tests/glm5_temp/_b3_npz.txt').write_text(chr(10).join(out),encoding='utf-8')
