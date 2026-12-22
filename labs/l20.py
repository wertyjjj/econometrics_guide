import numpy as np, pandas as pd
import statsmodels.formula.api as smf
rng = np.random.default_rng(9)
n = 3000
x = rng.uniform(-1, 1, n)                     # 跑分變數（以門檻為0）
D = (x >= 0).astype(int)
y = 1 + 0.6 * x + 0.3 * x**2 + 0.8 * D + rng.normal(scale=0.3, size=n)  # 真實跳幅0.8
df = pd.DataFrame({'y': y, 'x': x, 'D': D})

for h in [0.1, 0.25, 0.5, 1.0]:               # 不同頻寬
    s = df[df.x.abs() <= h]
    r = smf.ols('y ~ D * x', s).fit(cov_type='HC3')
    print(f'頻寬{h:<4} N={len(s):4d}  跳幅={r.params["D"]:.3f}  標準誤={r.bse["D"]:.3f}')
