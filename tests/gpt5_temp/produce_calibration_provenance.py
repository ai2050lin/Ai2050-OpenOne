"""Retain source locators for the small reference panel, without distributing publisher pages."""
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
from urllib.request import Request,urlopen

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from produce_state_sources import OUT
from produce_state_panel import PEARS,BANANA,UCR
from deploy.test_archive_client import save
from deploy.storage_policy import checked_dir
from shared.dist_protocol.test_archive import file_sha

if __name__=='__main__':
    checked_dir(OUT,32*2**20,operation='案例出处核对')
    src=[(PEARS,'California Pear Advisory Board, Ripening, Bartlett and Bosc paragraphs.'),
         (BANANA,'Natural ripening of Cavendish, figure 2A and associated whole-peel observations, stages 1 and 6.'),
         ('https://www.mango.org/wp-content/uploads/2017/10/Mango_Handling_and_Ripening_Protocol_Eng.pdf','National Mango Board, handling and ripening protocol, Ataulfo peel from harvest to ready-to-eat.'),
         ('https://www.mango.org/wp-content/uploads/2025/08/NMB-Mango-Varieties-July-2025.pdf','National Mango Board, Keitt variety characteristics and ripe skin.')]
    out=[dict(url=UCR,sha256=file_sha(OUT/'ucr-varieties.html'),location='Each cultivar heading, skin color unripe and ripe fields.')]
    for url,location in src:
        record=dict(url=url,location=location,checked_at=datetime.now(timezone.utc).isoformat())
        try:
            with urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=30) as response:
                contents=response.read(20*2**20);content_type=response.headers.get_content_type()
                if 'pdf' in url.lower():assert contents.startswith(b'%PDF-')
                else:assert 'Bartlett' in contents.decode('utf8','replace') and 'Bosc' in contents.decode('utf8','replace')
                assert len(contents)<20*2**20
                record.update(sha256=hashlib.sha256(contents).hexdigest(),bytes=len(contents),content_type=content_type)
        except Exception as exc:record['local_fetch_missing']=str(exc) or type(exc).__name__
        out.append(record)
    save(OUT/'calibration-provenance.json',out)
    print([(r['location'].split(',')[0],r.get('bytes'),r.get('local_fetch_missing')) for r in out])
