import numpy as np
z = np.load('tests/glm5/result/p4387_push_delta/raw_qwen.npz')
r40 = np.load('tests/glm5/result/p4340_src_dm/raw_qwen.npz')
kd = r40['kd'].astype(int)
wrong = np.load('tests/glm5/result/p4374_wrongdonor_ctrl/raw_qwen.npz')['wrong'].astype(int)
dc = kd[wrong]
EP_P, EP_M = 2, 1
print('dc uniq', np.unique(dc, return_counts=True))
dhit = [(z[f'{s}:delta_only_am'].astype(int) == dc).mean() for s in (1, 2, 3, 4)]
print('delta hits dc per step:', [round(float(x), 3) for x in dhit])
aP = (dc == EP_P)
aM = (dc == EP_M)
for s in (1, 2, 3, 4):
    sp = z[f'{s}:sumP_g8_am'].astype(int)
    sm = z[f'{s}:sumM_g8_am'].astype(int)
    print(f'step{s}: sumP agree(dc=2,n={int(aP.sum())}) dirwin={float((sp[aP] == 2).mean()):.3f}',
          f'conflict dirwin={float((sp[~aP] == 2).mean()):.3f}',
          f'| sumM agree(dc=1,n={int(aM.sum())}) dirwin={float((sm[aM] == 1).mean()):.3f}',
          f'conflict={float((sm[~aM] == 1).mean()):.3f}')
print()
sp = np.concatenate([z[f'{s}:sumP_g8_am'].astype(int) for s in (1, 2, 3, 4)])
sm = np.concatenate([z[f'{s}:sumM_g8_am'].astype(int) for s in (1, 2, 3, 4)])
dc4 = np.tile(dc, 4)
aP4 = np.tile(aP, 4)
aM4 = np.tile(aM, 4)
print('sumP conwin agree:', round(float((sp[aP4] == dc4[aP4]).mean()), 3),
      'conflict:', round(float((sp[~aP4] == dc4[~aP4]).mean()), 3))
print('sumM conwin agree:', round(float((sm[aM4] == dc4[aM4]).mean()), 3),
      'conflict:', round(float((sm[~aM4] == dc4[~aM4]).mean()), 3))
print('sumP dirwin agree:', round(float((sp[aP4] == 2).mean()), 3),
      'conflict:', round(float((sp[~aP4] == 2).mean()), 3))
print('sumM dirwin agree:', round(float((sm[aM4] == 1).mean()), 3),
      'conflict:', round(float((sm[~aM4] == 1).mean()), 3))
print()
for tag, ppref in (('sumP_g8', 'pushP_g8'), ('sumM_g8', 'pushM_g8')):
    for s in (1, 2, 3, 4):
        Ls = z[f'{s}:{tag}_logits'].astype(np.float64)
        Lp = z[f'{s}:{ppref}_logits'].astype(np.float64)
        Ld = z[f'{s}:delta_only_logits'].astype(np.float64)
        base = np.load(f'tests/glm5/result/p4342_margin_decomp/base_qwen_step{s}.npz')['base'].astype(np.float64)
        pred = Lp + Ld - base
        agr = float((np.argmax(Ls, 1) == np.argmax(pred, 1)).mean())
        rho = np.corrcoef(np.stack([Ls.ravel(), pred.ravel()]))[0, 1]
        print(f'{tag} step{s}: argmax_agree={agr:.3f} corr={rho:.4f}')
