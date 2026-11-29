from pathlib import Path
import sys,json
from urllib.parse import urlencode
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import digest

d=root/'tests/gpt5/result/flag_corner_identity_v1/diagonal-parts'
p=json.loads((d/'reference-protocol.json').read_bytes());c=Client(token_file=sys.argv[1])
prior=c.request('/runs?'+urlencode(dict(method=p['analysis']['method_version'],limit=8)))
assert prior['total']==0
pf=c.preflight(p);save(d/'reference-preflight.json',pf)
reg=c.start(pf,'flag-diagonal-atlas-'+digest(p)[:18],'new_acquisition','复用旧图样；首次用有明确方向的第二图册原像素审计同一旗的两个角，以及历史列左右歧义。')
save(d/'reference-registration.json',reg);print(reg['id'])
