"""Supplemental screen after opening: IDs explicitly appearing as JSON code and non-ASCII aliases."""
from p4582_stats import *
import re
def run():
    files=jsonread(R82/'quick.json')['files']
    seen={a['id']:[] for a in pl}
    bad=np.array([not all(t.isascii() for t in a['names'])for a in pl])
    rx=re.compile(rb'"(?:code|symbol|plant_id|plantCode|usda_code|usda_symbol)"\s*:\s*"([A-Z][A-Z0-9]{2,14})"')
    for f in files:
        with open(f,'rb')as inp:
            last0=b''
            while chunk:=inp.read(2**20):
                z=last0+chunk
                for v in set(rx.findall(z)):
                    k=v.decode()
                    if k in seen and f not in seen[k]:seen[k].append(f)
                last0=z[-96:]
    used={k:v for k,v in seen.items()if v}
    clean=keep&~bad&np.array([v['id'] not in used for v in pl])
    e=np.load(OUT/'errors.npy')
    x=e[clean[id0]].sum(0)
    strict=clean&clean[np.arange(N)^1]&paired&same
    a=np.load(TEST/'score.npy').reshape(N,2,2,11,11).astype(float)
    z=np.var(a-a[:,:,:,9:10],axis=-1)
    z=(z*ok[:,::-1,None,None]).sum((1,2))
    sel=strict&ok.any(1)
    t=dict(jsonHit=used,nonASCII=[(int(i),pl[i]['id'],pl[i]['names'][1])for i in np.where(bad)[0]],n=int(clean.sum()),r=(1-x/x[:,:1]).tolist(),strict=ratio(z[:,3]-z[:,2],z[:,0],sel))
    save(OUT/'sensitivity.json',t)
    print(t['n'],list(used),t['nonASCII'],np.round(np.array(t['r'])[:,[6,8,10]],5),t['strict'])
if __name__=='__main__':run()
