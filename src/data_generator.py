import numpy as np
import pandas as pd

def generate(n=5000, seed=0):
    np.random.seed(seed)
    risk = np.random.beta(2,5,n)
    feat1 = np.random.rand(n)
    feat2 = np.random.rand(n)

    fraud = (risk + np.random.randn(n)*0.1 > 0.6).astype(int)

    cost_verify = 0.2 + 0.3*np.random.rand(n)

    df = pd.DataFrame({
        "risk": risk,
        "feat1": feat1,
        "feat2": feat2,
        "fraud": fraud,
        "cost_verify": cost_verify
    })
    return df