import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from linearmodels.iv import IV2SLS
rng = np.random.default_rng(11)
n = 20000
ability = rng.normal(size=n)                  # 量不到的能力
Z = rng.binomial(1, 0.5, n)                   # 工具：例如抽籤
educ = 12 + 1.0 * Z + 0.8 * ability + rng.normal(size=n)
wage = 5 + 0.10 * educ + 0.5 * ability + rng.normal(scale=0.5, size=n)  # 真實報酬0.10
df = pd.DataFrame({'wage': wage, 'educ': educ, 'Z': Z})

print('OLS（有偏誤）：', round(smf.ols('wage ~ educ', df).fit().params['educ'], 3))
fs = smf.ols('educ ~ Z', df).fit(); print('第一階段係數：', round(fs.params['Z'], 3), ' F≈', round(fs.tvalues['Z'] ** 2, 1))
iv = IV2SLS.from_formula('wage ~ 1 + [educ ~ Z]', df).fit(cov_type='robust')
print('2SLS：', round(iv.params['educ'], 3), ' 標準誤：', round(iv.std_errors['educ'], 3))
