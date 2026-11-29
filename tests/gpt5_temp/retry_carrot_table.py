"""Retry the registered original table once; retain the original receipt and source gap."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tests/gpt5'))
from carrot_tissue_colour import fetch,read,save

w=Path(sys.argv[1]).resolve(strict=True)
assert read(w/'server-receipt.json')['readback_verified']
try:
    measurements,source=fetch()
    result=dict(verified=True,observations=measurements,source=source)
except Exception as exc:
    result=dict(verified=False,error=repr(exc),observations=[],endpoint='https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4921098/fullTextXML')
save(w/'source-retry.json',result)
print('recovered',result['verified'],len(result['observations']),result.get('error',''),flush=True)
