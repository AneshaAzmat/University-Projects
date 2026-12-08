
import numpy as np
import matplotlib.pyplot as plt

# 1. Input Image
image = np.array([
    [1, 2, 0],
    [3, 1, 2],
    [2, 0, 1]
])

# 2. Filter / Kernel
kernel = np.array([
    [1, 0],
    [0, -1]
])

stride = 1
padding = 0

print("========== CNN CALCULATION ==========")

print("\n1. INPUT IMAGE:")
print(image)

print("\n2. FILTER / KERNEL:")
print(kernel)

# 3. Output Size Calculation
n = image.shape[0]
f = kernel.shape[0]

output_size = ((n - f + 2 * padding) // stride) + 1

print("\n3. OUTPUT SIZE:")
print(f"({n} - {f} + 2*{padding}) / {stride} + 1")
print("Output size:", output_size, "x", output_size)

# 4. Padding
if padding > 0:
    image_padded = np.pad(
        image, padding, mode='constant'
    )
else:
    image_padded = image.copy()

print("\n4. IMAGE AFTER PADDING:")
print(image_padded)

# 5. Convolution
feature_map = np.zeros((output_size, output_size))

print("\n5. CONVOLUTION CALCULATIONS:")

for i in range(output_size):
    for j in range(output_size):

        region = image_padded[
            i*stride:i*stride+f,
            j*stride:j*stride+f
        ]

        result = np.sum(region * kernel)
        feature_map[i, j] = result

        print(f"\nPosition ({i+1},{j+1}):")
        print("Image region:")
        print(region)
        print("Multiplication:")
        print(region * kernel)
        print("Sum =", result)

print("\n6. FINAL FEATURE MAP:")
print(feature_map.astype(int))

# 6. ReLU Activation
relu_output = np.maximum(0, feature_map)

print("\n7. RELU OUTPUT:")
print(relu_output.astype(int))

# 7. Max Pooling (2x2, stride=2)
pool_size = 2
pool_stride = 2

pool_rows = (relu_output.shape[0] - pool_size) // pool_stride + 1
pool_cols = (relu_output.shape[1] - pool_size) // pool_stride + 1

pooled_output = np.zeros((pool_rows, pool_cols))

for i in range(pool_rows):
    for j in range(pool_cols):

        region = relu_output[
            i*pool_stride:i*pool_stride+pool_size,
            j*pool_stride:j*pool_stride+pool_size
        ]

        pooled_output[i, j] = np.max(region)

        print("\nMAX POOLING REGION:")
        print(region)
        print("Maximum value:", np.max(region))

print("\n8. FINAL MAX POOLING OUTPUT:")
print(pooled_output.astype(int))

# 8. Graph Visualization
fig, axes = plt.subplots(2, 3, figsize=(12, 8))

matrices = [
    (image, "Input Image (3x3)"),
    (kernel, "Filter / Kernel (2x2)"),
    (feature_map, "Convolution Feature Map"),
    (relu_output, "ReLU Output"),
    (pooled_output, "Max Pooling Output")
]

for ax, (matrix, title) in zip(axes.flat, matrices):
    ax.imshow(matrix, cmap="viridis", interpolation="nearest")
    ax.set_title(title, fontsize=11, fontweight="bold")

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j, i, str(int(matrix[i, j])),
                ha="center", va="center",
                color="white", fontsize=13,
                fontweight="bold"
            )

    ax.set_xticks(range(matrix.shape[1]))
    ax.set_yticks(range(matrix.shape[0]))

axes[1, 2].axis("off")

plt.suptitle(
    "CNN: Convolution, ReLU and Max Pooling",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()
plt.savefig("cnn_results.png", dpi=300, bbox_inches="tight")
plt.show()

print("\nGraph saved successfully as cnn_results.png")
print("\n========== CNN PROGRAM COMPLETED ==========")
