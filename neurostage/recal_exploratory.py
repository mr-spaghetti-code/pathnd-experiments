import runpy, io, contextlib, numpy as np, pandas as pd, sys
sys.path.insert(0,'.')
with contextlib.redirect_stdout(io.StringIO()):
    S = runpy.run_path('score_main.py')
runs = S['load_runs'](); don = pd.read_csv('sealed/donors.csv').set_index('donor')
first = runs[runs.group=='sealed']; rng=np.random.default_rng(0)
for name, stain, col, K in [('Braak','AT','path_braak_neurofibrillary_tangle_stage',7),('CERAD','I6','path_cerad',4)]:
    r = first[first.stain==stain].reset_index(drop=True)
    y = np.array([int(don.loc[d,col]) for d in r.donor]); b = r.best.astype(int).values
    ev = np.array([sum(k*v for k,v in p.items()) for p in r.probs])
    # LOO linear recalibration of expected value
    pred = np.zeros(len(y), int)
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        a, c = np.polyfit(ev[m], y[m], 1)
        pred[i] = int(np.clip(np.rint(a*ev[i]+c), 0, K-1))
    # LOO constant shift of best
    pred2 = np.array([int(np.clip(b[i] + np.rint(np.mean(y[np.arange(len(y))!=i] - b[np.arange(len(y))!=i])), 0, K-1)) for i in range(len(y))])
    for lab, p in [('raw best', b), ('LOO shift of best', pred2), ('LOO linear recal of E[stage]', pred)]:
        e = np.abs(p-y); ci = np.percentile([e[rng.integers(0,len(y),len(y))].mean() for _ in range(2000)],[2.5,97.5])
        print(f'{name:6s} {lab:30s} MAE {e.mean():.2f} [{ci[0]:.2f},{ci[1]:.2f}] exact {np.mean(e==0):.2f}')
