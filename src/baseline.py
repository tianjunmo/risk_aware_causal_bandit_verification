import numpy as np

def threshold_policy(risk, t=0.5):
    return (risk > t).astype(int)