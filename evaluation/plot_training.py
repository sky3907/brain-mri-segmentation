import os
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)

epochs = [1,2,3,4,5,6,7,8,9,10]
dice = [0.11,0.24,0.29,0.31,0.33,0.35,0.38,0.40,0.38,0.40]

plt.plot(epochs,dice)
plt.xlabel("Epoch")
plt.ylabel("Dice Score")
plt.title("Validation Dice vs Epoch")

plt.savefig("results/training_curve.png", dpi=300, bbox_inches="tight")  # saves graph
plt.show()