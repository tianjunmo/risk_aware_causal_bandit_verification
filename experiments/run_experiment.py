import numpy as np
from src.data_generator import generate
from src.preprocessing import split
from src.baseline import threshold_policy
from src.model import LinUCB
from src.evaluation import evaluate

df = generate()
train, test = split(df)

# baseline
a_base = threshold_policy(test["risk"].values)

# bandit
model = LinUCB(d=3, alpha=0.5)
actions = []

for _, row in test.iterrows():
    x = row[["risk","feat1","feat2"]].values
    score = model.predict(x)
    a = int(score > 0)
    r = a * (row["fraud"] - row["cost_verify"])
    model.update(x, r)
    actions.append(a)

actions = np.array(actions)

print("Baseline:", evaluate(a_base, test["fraud"], test["cost_verify"]))
print("Bandit:", evaluate(actions, test["fraud"], test["cost_verify"]))