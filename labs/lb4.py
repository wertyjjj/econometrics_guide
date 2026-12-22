import numpy as np, pandas as pd
import statsmodels.formula.api as smf
rng = np.random.default_rng(8)
n = 3000
lev = rng.uniform(0, 10, n)                    # 負債比率
p = 1 / (1 + np.exp(-(-5.5 + 1.1 * lev)))
df = pd.DataFrame({'default': rng.binomial(1, p), 'lev': lev})

logit = smf.logit('default ~ lev', df).fit(disp=0)
lpm = smf.ols('default ~ lev', df).fit(cov_type='HC3')
print('logit係數：', round(logit.params['lev'], 3), ' 勝算比：', round(np.exp(logit.params['lev']), 2))
me = logit.get_margeff(at='overall')   # 平均邊際效果AME
print('平均邊際效果AME：', round(float(me.margeff[0]), 3))
print('LPM係數：', round(lpm.params['lev'], 3))
print('LPM預測值範圍：', round(lpm.fittedvalues.min(), 2), '到', round(lpm.fittedvalues.max(), 2))
