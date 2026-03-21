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
    img = Image.open(image_path
