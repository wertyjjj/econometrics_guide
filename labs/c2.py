import numpy as np, pandas as pd, statsmodels.formula.api as smf
rng = np.random.default_rng(2)
# 兩段期間：後期斜率變大（結構改變）
n1 = n2 = 40
x = rng.uniform(0, 10, n1 + n2)
D = np.r_[np.zeros(n1), np.ones(n2)]
y = 2 + 1.0 * x + D * (1 + 0.5 * x) + rng.normal(0, 2, n1 + n2)
df = pd.DataFrame({'y': y, 'x': x, 'D': D})

# 1. 受限F：H0: β2＝β3＝0（後期截距、斜率都沒變）
full = smf.ols('y ~ x + D + D:x', df).fit()
print(full.f_test('D = 0, D:x = 0'))

# 2. 傳統Chow：分開跑 vs 合併跑
k = 2
rss1 = smf.ols('y ~ x', df[df.D == 0]).fit().ssr   # statsmodels的ssr就是殘差平方和
rss2 = smf.ols('y ~ x', df[df.D == 1]).fit().ssr
rssp = smf.ols('y ~ x', df).fit().ssr
F = ((rssp - rss1 - rss2) / k) / ((rss1 + rss2) / (n1 + n2 - 2 * k))
print('Chow F＝', round(F, 3))
