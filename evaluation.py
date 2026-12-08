import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
# Load trained model
model = load_model("resnet50_brain_tumor.h5")
# Load testing dataset
test_datagen = ImageDataGenerator(rescale=1./255)

test_data = test_datagen.flow_from_directory(
    "Dataset/Testing",
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical",
    shuffle=False
)
# Prediction
predictions = model.predict(test_data)
y_pred = np.argmax(predictions, axis=1)
y_true = test_data.classes
# Class names
class_names = list(test_data.class_indices.keys())
num_classes = len(class_names)
# Accuracy
accuracy = np.mean(y_true == y_pred)
# Confusion Matrix - without sklearn
cm = np.zeros((num_classes, num_classes), dtype=int)
for actual, predicted in zip(y_true, y_pred):
    cm[actual, predicted] += 1
# Calculate Precision, Recall and F1-score
precision_list = []
recall_list = []
f1_list = []
for i in range(num_classes):
    true_positive = cm[i, i]
    false_positive = np.sum(cm[:, i]) - true_positive
    false_negative = np.sum(cm[i, :]) - true_positive
    precision = (
        true_positive / (true_positive + false_positive)
        if (true_positive + false_positive) > 0 else 0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if (true_positive + false_negative) > 0 else 0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0
    )
    precision_list.append(precision)
    recall_list.append(recall)
    f1_list.append(f1)
# Weighted averages
class_counts = np.bincount(y_true, minlength=num_classes)
weights = class_counts / len(y_true)
precision_weighted = np.sum(np.array(precision_list) * weights)
recall_weighted = np.sum(np.array(recall_list) * weights)
f1_weighted = np.sum(np.array(f1_list) * weights)
# Display results
print("\n===== MODEL EVALUATION =====")
print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision_weighted * 100:.2f}%")
print(f"Recall    : {recall_weighted * 100:.2f}%")
print(f"F1-Score  : {f1_weighted * 100:.2f}%")
print("\n===== CLASS-WISE RESULTS =====")
for i, name in enumerate(class_names):
    print(
        f"{name}: "
        f"Precision={precision_list[i]*100:.2f}%  "
        f"Recall={recall_list[i]*100:.2f}%  "
        f"F1={f1_list[i]*100:.2f}%"
    )
# Display confusion matrix
print("\n===== CONFUSION MATRIX =====")
print(cm)
# Plot confusion matrix using matplotlib only
plt.figure(figsize=(8, 6))
plt.imshow(cm)
plt.title("Confusion Matrix - ResNet-50")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.xticks(range(num_classes), class_names, rotation=45)
plt.yticks(range(num_classes), class_names)
for i in range(num_classes):
    for j in range(num_classes):
        plt.text(j, i, cm[i, j], ha="center", va="center")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()