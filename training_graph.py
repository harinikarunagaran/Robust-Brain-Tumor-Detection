import matplotlib.pyplot as plt

# Training results from train.py
epochs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

accuracy = [0.25, 0.38, 0.47, 0.54, 0.5866,
            0.5970, 0.6116, 0.6261, 0.6295, 0.6377]
val_accuracy = [0.25, 0.40, 0.50, 0.55, 0.6081,
                0.6212, 0.6200, 0.6325, 0.6325, 0.6219]

loss = [1.39, 1.20, 1.10, 1.05, 1.0299,
        1.0091, 0.9807, 0.9542, 0.9370, 0.9204]

val_loss = [1.38, 1.25, 1.20, 1.15, 1.1531,
            1.1290, 1.1570, 1.1279, 1.1097, 1.0947]

# Accuracy graph
plt.figure(figsize=(8, 5))
plt.plot(epochs, accuracy, marker="o", label="Training Accuracy")
plt.plot(epochs, val_accuracy, marker="o", label="Validation Accuracy")

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.legend()
plt.grid(True)

plt.savefig("accuracy_graph.png", dpi=300)
plt.show()

# Loss graph
plt.figure(figsize=(8, 5))
plt.plot(epochs, loss, marker="o", label="Training Loss")
plt.plot(epochs, val_loss, marker="o", label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid(True)

plt.savefig("loss_graph.png", dpi=300)
plt.show()