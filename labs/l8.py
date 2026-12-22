import numpy as np, pandas as pd
import statsmodels.formula.api as smf
rng = np.random.default_rng(42)
n = 1000
Z = rng.normal(size=n)                    # 混淆變數（例如能力）
X = 0.5 * Z + rng.normal(size=n)          # X受Z影響
Y = 1 + 2 * X + 3 * Z + rng.normal(size=n)  # 真實效果：X→Y＝2
df = pd.DataFrame({'Y': Y, 'X': X, 'Z': Z})

short = smf.ols('Y ~ X', df).fit()        # 漏掉Z
long_ = smf.ols('Y ~ X + Z', df).fit()    # 控制Z
delta = smf.ols('Z ~ X', df).fit().params['X']
print('漏掉Z的係數：', round(short.params['X'], 3))
print('控制Z的係數：', round(long_.params['X'], 3))
print('用公式預測：2 + 3 × δ =', round(2 + 3 * delta, 3))
