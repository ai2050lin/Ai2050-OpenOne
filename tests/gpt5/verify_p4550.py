"""Exact re-serialization check for main and supplemental P4550 outputs. Same machine only."""
from p4550_base import *
import p4550_audit as primary
import p4550_color as color
import p4550_attention as attention
import contrast_p4550 as contrasts
from unittest.mock import patch
def check(d,tab,rows,write):
    require(not write,'read only')
    # DictWriter writes None to the empty field. Keep every other cell exact.
    normalized=[{k:('' if v is None else v)for k,v in row.items()}for row in rows]
    print(tab,len(rows),'empty',sum(v is None for row in rows for v in row.values()))
    check41(d,tab,normalized,False)
def audit():
    primary.audit()
    require(sha(D/'final.json')==contrasts.MAIN,'manifest')
    require(verify('contrast')=='538d22c15c8290d0bc6642f7b010712798c39b605d91874d0c98865991d61831','supplement')
    with threadpool_limits(limits=3):
        with patch.object(color,'check41',check):color.run(D/'color/local',False)
        attention.run(D/'attention/local',False)
        contrasts.run(D/'contrast/local',False)
    print('OK',now(),sha(Path(__file__)))
if __name__=='__main__':audit()
