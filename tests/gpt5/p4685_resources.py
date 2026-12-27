"""Summarize actual execution logs and unmodified checkpoint sources."""
from p4685_panel import *
import re
def main():
    out={}
    for stage in ('qt','q','qi','gt','g','gi','failed_qc','qc','gc'):
        d=B/stage
        log=(d/'progress.log').read_text().strip().splitlines()
        def maximum(k):
            return max(float(i)for i in re.findall(r'\b'+k+r'=([\d.]+)','\n'.join(log)))
        record=dict(start=read(d/'plan.json')['start'],lastProgress=log[-1][:19],
                    peakMiB=maximum('peak'),sharedMiB=maximum('shared'),elapsedSec=maximum('elapsed'),
                    peakHostBytes=read(d/'audit.json')['peak_host']if (d/'audit.json').exists() else None)
        out[stage]=record
    out['placement']=[dict(layer=k,origin='BF16 safetensors via CPU',execution='cuda:0 float32',release='meta') for k in range(40)]
    write(B/'resources.json',out)
    print('peaks',*[max(v[key]or 0 for k,v in out.items()if k!='placement')for key in ['peakMiB','sharedMiB','peakHostBytes']])
if __name__=='__main__':main()
