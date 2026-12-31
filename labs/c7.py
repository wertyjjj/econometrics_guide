import numpy as np, pandas as pd, statsmodels.formula.api as smf
rng = np.random.default_rng(7)
n = 300
X1 = rng.normal(size=n)
X2 = 0.4 * X1 + rng.normal(size=n)
Z = rng.normal(size=n)                      # 和Y無關的變數
Y = 1 + 2 * X1 + 3 * X2 + rng.normal(size=n)
df = pd.DataFrame({'Y': Y, 'X1': X1, 'X2': X2, 'Z': Z})

for f in ['Y ~ X1', 'Y ~ X1 + X2', 'Y ~ X1 + X2 + Z']:
    m = smf.ols(f, df).fit()
    print(f'{f:16s} β̂1＝{m.params["X1"]:.3f}  SE＝{m.bse["X1"]:.3f}  '
          f'調整R²＝{m.rsquared_adj:.3f}  AIC＝{m.aic:.1f}  BIC＝{m.bic:.1f}')
