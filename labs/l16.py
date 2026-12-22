import numpy as np, pandas as pd
from linearmodels.panel import PanelOLS
import statsmodels.formula.api as smf
rng = np.random.default_rng(3)
N, T = 200, 6
firm = np.repeat(np.arange(N), T); year = np.tile(np.arange(T), N)
alpha = rng.normal(size=N)[firm] * 3          # 公司固定特質（如管理能力）
X = -0.8 * alpha + rng.normal(size=N * T)     # 好公司X反而低
Y = alpha + 1.0 * X + rng.normal(size=N * T)  # 真實效果1.0
df = pd.DataFrame({'Y': Y, 'X': X, 'firm': firm, 'year': year})

print('混合OLS：', round(smf.ols('Y ~ X', df).fit().params['X'], 3))
p = df.set_index(['firm', 'year'])
fe = PanelOLS.from_formula('Y ~ X + EntityEffects + TimeEffects', p).fit(cov_type='clustered', cluster_entity=True)
print('雙向固定效果：', round(fe.params['X'], 3), ' 群聚標準誤：', round(fe.std_errors['X'], 3))
