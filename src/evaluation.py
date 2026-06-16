import numpy as np

def evaluate(actions, fraud, cost):
    reward = actions * (fraud - cost)
    return {
        "avg_reward": float(np.mean(reward)),
        "fraud_caught": float(np.sum(actions * fraud)),
        "avg_cost": float(np.mean(actions * cost))
    }