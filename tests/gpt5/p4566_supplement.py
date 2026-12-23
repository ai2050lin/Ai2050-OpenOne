"""Small companion data for precision drilldown. No intervention values for unlabeled cases."""
from p4566_material import *
d=DIR/'precision/local'
check_write(DIR,32*2**20)
idx=jsonread(d/'index.json')
check(d/'field.npz',idx['files']['field.npz'])
f=np.load(d/'field.npz')
need(np.array_equal(f['ids'],np.r_[:320,1984:3960]),'mapping')
out=DIR/'comparison'
out.mkdir()
f['score'].astype('<f4').tofile(out/'precision.bin')
save(out/'index.json',dict(source=sha(d/'index.json'),script=sha(Path(__file__)),record=32*11*4,length=2296,sha=sha(out/'precision.bin')))
print(sha(out/'precision.bin'))
