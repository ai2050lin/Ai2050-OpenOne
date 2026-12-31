from p4801_specific import *
def fixed(doc,*args):
    a=prep(doc,*args)
    for k in ['rawA','rawB']:a['flags'][k]=t.zeros_like(a['mode'],dtype=t.bool)
    return a
if __name__=='__main__':
    verify(R/'supp.json')
    if 'seal'in sys.argv:
        assert not (R/'retry.json').exists()
        write(R/'retry.json',links([src/'p4801_retry.py',R/'supp.json',R/'specific/error.log']))
    else:
        verify(R/'retry.json')
        engine.arms=audit_arms;engine.prepare=fixed;engine.intervene=audit_unit;engine.stage='fixed';engine.go('glm')
