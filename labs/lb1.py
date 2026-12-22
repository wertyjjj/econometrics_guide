import numpy as np, pandas as pd
import statsmodels.api as sm
rng = np.random.default_rng(21)
T, N = 120, 300                                # 120個月、300檔股票
rows = []
for t in range(T):
    size = rng.normal(size=N); mom = rng.normal(size=N)
    ret = 0.5 + 0.10 * mom - 0.05 * size + rng.normal(scale=5, size=N) + rng.normal()  # 每月共同衝擊
    rows.append(pd.DataFrame({'t': t, 'ret': ret, 'mom': mom, 'size': size}))
df = pd.concat(rows)
# 第一步：每月橫斷面迴歸
g = df.groupby('t').apply(lambda d: sm.OLS(d.ret, sm.add_constant(d[['mom', 'size']])).fit().params)
# 第二步：對係數時間序列取平均與t值
for c in ['mom', 'size']:
    m, se = g[c].mean(), g[c].std(ddof=1) / np.sqrt(T)
    print(f'{c:5s} 平均係數={m:.3f}  FM標準誤={se:.3f}  t={m/se:.2f}')
