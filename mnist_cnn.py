
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense, Dropout

# Create results folder
os.makedirs("results", exist_ok=True)

# 1. Load MNIST Dataset
print("Loading MNIST Dataset...")

(x_train, y_train), (x_test, y_test) = mnist.load_data()

# 2. Explore Dataset
print("\n========== DATASET INFORMATION ==========")
print("Training Images:", x_train.shape[0])
print("Testing Images:", x_test.shape[0])
print("Image Dimensions:", x_train.shape[1:])
print("Number of Classes:", len(np.unique(y_train)))
print("Class Labels:", np.unique(y_train))

# Display Sample Images
plt.figure(figsize=(10, 4))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_train[i], cmap="gray")
    plt.title("Label: " + str(y_train[i]))
    plt.axis("off")

plt.suptitle("Sample MNIST Handwritten Digits")
plt.tight_layout()
plt.savefig("results/sample_images.png", dpi=300)
plt.show()

# 3. Preprocessing
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Add channel dimension
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

print("\nTraining Shape After Reshape:", x_train.shape)
print("Testing Shape After Reshape:", x_test.shape)

# 4. Build CNN Model
model = Sequential([
    tf.keras.Input(shape=(28, 28, 1)),

    Conv2D(32, (3, 3), activation="relu"),
    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D(pool_size=(2, 2)),

    Flatten(),

    Dense(128, activation="relu"),
    Dropout(0.3),

    Dense(10, activation="softmax")
])

print("\n========== CNN MODEL SUMMARY ==========")
model.summary()

# 5. Compile Model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 6. Train Model
print("\n========== MODEL TRAINING ==========")

history = model.fit(
    x_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.2,
    verbose=1
)

# 7. Evaluate Model
print("\n========== MODEL EVALUATION ==========")

test_loss, test_accuracy = model.evaluate(
    x_test, y_test, verbose=0
)

print("Test Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")

# Plot Accuracy
plt.figure(figsize=(8, 5))

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("CNN Training and Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()
plt.savefig("results/accuracy_graph.png", dpi=300)
plt.show()

# Plot Loss
plt.figure(figsize=(8, 5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("CNN Training and Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.savefig("results/loss_graph.png", dpi=300)
plt.show()

# 8. Display Predictions for 5 Test Images
predictions = model.predict(x_test[:5], verbose=0)

predicted_labels = np.argmax(predictions, axis=1)

print("\n========== FIVE TEST PREDICTIONS ==========")

plt.figure(figsize=(12, 4))

for i in range(5):

    actual = y_test[i]
    predicted = predicted_labels[i]

    print(
        "Image", i + 1,
        "| Actual:", actual,
        "| Predicted:", predicted
    )

    plt.subplot(1, 5, i + 1)
    plt.imshow(x_test[i].reshape(28, 28), cmap="gray")

    color = "green" if actual == predicted else "red"

    plt.title(
        f"Actual: {actual}\nPredicted: {predicted}",
        color=color
    )

    plt.axis("off")

plt.suptitle("MNIST CNN Prediction Results")
plt.tight_layout()
plt.savefig("results/predictions.png", dpi=300)
plt.show()

# Save Trained Model
model.save("results/mnist_cnn_model.keras")

print("\n========== PROJECT COMPLETED ==========")
print("All graphs and trained model saved in results folder.")
