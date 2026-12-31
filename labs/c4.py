import numpy as np, pandas as pd, statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor as vif
rng = np.random.default_rng(4)
n = 30
for r in [0.3, 0.95]:
    X1 = rng.normal(size=n)
    X2 = r * X1 + np.sqrt(1 - r**2) * rng.normal(size=n)
    Y = 1 + 1 * X1 + 1 * X2 + rng.normal(size=n)
    X = sm.add_constant(np.column_stack([X1, X2]))
    m = sm.OLS(Y, X).fit()
    print(f'相關約{r}：VIF＝{vif(X, 1):.2f}　SE(β̂1)＝{m.bse[1]:.3f}　t1＝{m.tvalues[1]:.2f}　整體F的p值＝{m.f_pvalue:.1e}')
