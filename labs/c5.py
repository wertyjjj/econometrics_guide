import numpy as np, statsmodels.api as sm
from statsmodels.stats.diagnostic import het_white
rng = np.random.default_rng(5)
n = 200
X = rng.uniform(1, 10, n)
u = rng.normal(0, 1, n) * np.sqrt(X)       # Var(u)＝σ²X：X越大越分散
Y = 2 + 1.5 * X + u
Xc = sm.add_constant(X)

ols = sm.OLS(Y, Xc).fit()
lm, lm_p, f, f_p = het_white(ols.resid, Xc)
print(f'White檢定 nR²＝{lm:.2f}，p值＝{lm_p:.4f}')
print('OLS一般SE：', ols.bse.round(3))
print('White穩健SE（HC3）：', ols.get_robustcov_results('HC3').bse.round(3))
wls = sm.WLS(Y, Xc, weights=1 / X).fit()   # 權重＝1／變異數
print('WLS係數：', wls.params.round(3), '　SE：', wls.bse.round(3))
