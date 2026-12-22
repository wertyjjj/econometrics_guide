import numpy as np
rng = np.random.default_rng(0)
def one_sample(n=500):
    Z = rng.normal(size=n)
    X = 0.5 * Z + rng.normal(size=n)
    Y = 2 * X + 3 * Z + rng.normal(size=n)       # 真實效果2
    X_noisy = X + rng.normal(size=n)             # X量不準（衡量誤差）
    ols = lambda x, y: np.polyfit(x, y, 1)[0]
    A = np.column_stack([np.ones(n), X, Z])
    full = np.linalg.lstsq(A, Y, rcond=None)[0][1]
    return full, ols(X, Y), ols(X_noisy, Y - 3 * Z)
res = np.array([one_sample() for _ in range(1000)])
for name, col in zip(['控制Z（正確）', '漏掉Z', 'X有衡量誤差'], res.T):
    print(f'{name:10s} 平均={col.mean():.3f}  標準差={col.std():.3f}')
