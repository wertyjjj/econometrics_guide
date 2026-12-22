import numpy as np, pandas as pd
import statsmodels.formula.api as smf
rng = np.random.default_rng(5)
units, T = 100, 8
d = pd.DataFrame([(i, t) for i in range(units) for t in range(T)], columns=['unit', 't'])
d['treat'] = (d.unit < 50).astype(int)        # 前50個單位是處理組
d['post'] = (d.t >= 5).astype(int)            # 第5期起政策生效
u = rng.normal(size=units)[d.unit] * 2        # 單位固定差異
d['Y'] = 10 + u + 0.5 * d.t + 3 * d.treat + 2.0 * d.treat * d.post + rng.normal(size=len(d))

did = smf.ols('Y ~ treat * post', d).fit(cov_type='cluster', cov_kwds={'groups': d.unit})
print('DID係數（真值2）：', round(did.params['treat:post'], 3), ' 標準誤：', round(did.bse['treat:post'], 3))
# 事件研究：以第4期為基準
for k in range(T):
    d[f'e{k}'] = ((d.t == k) & (d.treat == 1)).astype(int)
f = 'Y ~ ' + ' + '.join(f'e{k}' for k in range(T) if k != 4) + ' + C(unit) + C(t)'
es = smf.ols(f, d).fit(cov_type='cluster', cov_kwds={'groups': d.unit})
print('事件研究係數（基準第4期）：', {k: round(float(es.params[f'e{k}']), 2) for k in range(T) if k != 4})
