import sys
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from scipy.ndimage import convolve

# Check for image path argument
if len(sys.argv) < 2:
    print("Usage: python real_image_edges.py <image_path>")
    print("Example: python real_image_edges.py test_photo.jpg")
    sys.exit(1)

image_path = sys.argv[1]

def rgb_to_grayscale(image):
    """Convert RGB image to grayscale"""
    if len(image.shape) == 3:
        return np.dot(image[..., :3], [0.299, 0.587, 0.114])
    return image

def sobel_edge_detection(image):
    """Detect edges using Sobel operator - scipy C backend, much faster"""
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)

    gradient_x = convolve(image.astype(np.float32), sobel_x)
    gradient_y = convolve(image.astype(np.float32), sobel_y)

    magnitude = np.sqrt(gradient_x**2 + gradient_y**2)
    magnitude = (magnitude / magnitude.max()) * 255

    return magnitude.astype(np.uint8)

# Load image
print(f"Loading image: {image_path}")
try:
    img = Image.open(image_path)
except FileNotFoundError:
    print(f"Error: Could not find image '{image_path}'")
    sys.exit(1)

# Resize if too large
max_size = 800
if max(img.size) > max_size:
    ratio = max_size / max(img.size)
    new_size = tuple([int(x * ratio) for x in img.size])
    img = img.resize(new_size, Image.Resampling.LANCZOS)
    print(f"Resized to: {img.size}")

# Convert to grayscale
img_array = np.array(img)
gray_image = rgb_to_grayscale(img_array)

print(f"Processing {gray_image.shape[0]}x{gray_image.shape[1]} image...")

# Detect edges
edges = sobel_edge_detection(gray_image)

# Thresholds
thresholds = [20, 40, 60]

# Visualize
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.patch.set_facecolor('#111111')

axes[0, 0].imshow(img)
axes[0, 0].set_title('Original Image', color='white')
axes[0, 0].axis('off')

axes[0, 1].imshow(gray_image, cmap='gray')
axes[0, 1].set_title('Grayscale', color='white')
axes[0, 1].axis('off')

# Changed from 'hot' to 'gray' for edge magnitude - less dramatic, more useful
axes[0, 2].imshow(edges, cmap='gray')
axes[0, 2].set_title('Edge Magnitude', color='white')
axes[0, 2].axis('off')

for i, thresh in enumerate(thresholds):
    binary = np.zeros_like(edges)
    binary[edges > thresh] = 255

    axes[1, i].imshow(binary, cmap='gray')
    axes[1, i].set_title(f'Threshold = {thresh}', color='white')
    axes[1, i].axis('off')

    edge_percentage = 100 * np.sum(binary > 0) / binary.size
    axes[1, i].text(10, 30, f'{edge_percentage:.1f}% edges',
                    color='white', fontsize=10,
                    bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))

for ax in axes.flat:
    ax.set_facecolor('#111111')

plt.tight_layout()
plt.savefig('real_image_edges.png', dpi=150, facecolor='#111111')

print("\nEdge Detection Complete!")
print(f"Saved: real_image_edges.png")
