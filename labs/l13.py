import numpy as np, pandas as pd
import statsmodels.formula.api as smf
rng = np.random.default_rng(1)
G, m = 50, 20                              # 50家公司 × 20年
firm = np.repeat(np.arange(G), m)
X = rng.normal(size=G)[firm] + rng.normal(size=G * m)   # X在公司內相關
u = rng.normal(size=G)[firm] * 2 + rng.normal(size=G * m)  # 誤差也在公司內相關
Y = 1 + 0.3 * X + u
df = pd.DataFrame({'Y': Y, 'X': X, 'firm': firm})

m0 = smf.ols('Y ~ X', df).fit()                                   # 一般
m1 = smf.ols('Y ~ X', df).fit(cov_type='HC3')                     # 穩健
m2 = smf.ols('Y ~ X', df).fit(cov_type='cluster', cov_kwds={'groups': df['firm']})  # 群聚
for name, r in [('一般', m0), ('穩健HC3', m1), ('公司群聚', m2)]:
    print(f"{name:6s} 係數={r.params['X']:.3f}  標準誤={r.bse['X']:.3f}  t={r.tvalues['X']:.2f}")
print(m2.summary().tables[1])
