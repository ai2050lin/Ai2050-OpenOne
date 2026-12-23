"""Re-use unchanged single-name metrics, checking hs35..40 against each original file manifest."""
import p4549_base
import p4549_solo as solver
from p4549_base import *
def extended():
    checks=checked_states()
    require(len(checks)==35,'P4531 range')
    origin=np.load(source(4531,'material','panel.npz'))['origin']
    for l in range(35,41):
        name=f'hs{l}.npy'
        for d in engine.DIR30:
            ix=read(d/'index.json')
            require(ix['state']=='completed'and ix['files'][name]==sha(d/name),'source '+str(d/name))
        raw=engine.fetch30(origin,l)
        checks.append(hashlib.sha256(raw.tobytes()).hexdigest())
    return checks
if __name__=='__main__':
    spec=read(D/'single/offline_plan.json')['design']
    spec.update(check='P4531 replay covers 0..34. Verify 35..40 in their six original hash inventories then verify the actual assembled tensors, no design change.',indexes={str(d):sha(d/'index.json')for d in engine.DIR30})
    solver.checked_states=extended
    calc(protocol('isolated',spec,['solo','rank','material','restore'],['roster','freeze']),solver.run)
