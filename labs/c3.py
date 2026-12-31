import numpy as np, pandas as pd, statsmodels.formula.api as smf
rng = np.random.default_rng(3)
season = np.repeat(['春', '夏', '秋', '冬'], 25)
mu = {'春': 40, '夏': 48, '秋': 35, '冬': 42}
df = pd.DataFrame({'季節': season,
                   '銷售': [mu[s] + rng.normal(0, 3) for s in season]})

# 以冬天為基準類
m1 = smf.ols("銷售 ~ C(季節, Treatment('冬'))", df).fit()
print(m1.params.round(2))
# 改以夏天為基準類：預測值完全一樣，只是係數換了比較對象
m2 = smf.ols("銷售 ~ C(季節, Treatment('夏'))", df).fit()
print(m2.params.round(2))
print('各季平均：', df.groupby('季節')['銷售'].mean().round(2).to_dict())
print('兩模型預測值相同：', np.allclose(m1.fittedvalues, m2.fittedvalues))
