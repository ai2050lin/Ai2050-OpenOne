"""Save only the disk counters from the authenticated center overview."""
import argparse
import json
from pathlib import Path
import sys
from urllib.request import Request

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.test_archive_client import Client, save

p=argparse.ArgumentParser()
p.add_argument('--token-file',type=Path,required=True)
args=p.parse_args()
client=Client(token_file=args.token_file)
request=Request(client.base+'/api/admin/data/overview',headers=client.auth)
with client.http.open(request,timeout=90) as response:
    storage=json.load(response)['storage']
record={'endpoint':'/api/admin/data/overview','disk':storage['disk'],'computed_at':storage['computed_at']}
save(ROOT/'tests/glm5/result/color_b39_draft_dose_v1/center-storage.json',record)
print(json.dumps(record))
