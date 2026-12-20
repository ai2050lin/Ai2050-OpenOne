"""P4541 fixed output schema. Keep the dependency hashed by trace unchanged."""
import p4541_route as route
from p4541_base import *
def fixed(d,name,rows,write):
    if name=='match.csv':
        def convert(r):
            key,ctrl=('V','wrongV') if r['arm']=='V' else ('heads','wrongHead')
            return {**{k:v for k,v in r.items() if k not in (key,ctrl)},'actualR':r[key],'rolledR':r[ctrl]}
        rows=[convert(r)for r in rows]
    check41(d,name,rows,write)
if __name__=='__main__':
    require(sys.argv[1]=='source','source')
    spec=read(DIR/'route/offline_plan.json')['design']
    spec.update(recovery='Replace inconsistent CSV column names only; untouched causal inputs and scoring. Both directions and both positions included.',failed=sha(DIR/'route/local/index.json'))
    route.check41=fixed
    cpu('paired',plan(spec,['bridge','source','route','paired'],['source']),route.run)
