"""Recover the exact original three-unit weight indices from the sealed map."""
import p4740_run as run
import sys
main=run.run
def restored(doc):
    doc['units']=run.np.load(run.old39/run.s.tag/'map.npz')['idx'][:3].tolist()
    main(doc)
if __name__=='__main__':
    run.run=restored
    if sys.argv[1]=='serial':run.run_serial(__file__)
    else:run.go(sys.argv[1])
