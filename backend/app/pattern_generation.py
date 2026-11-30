import cv2
import numpy as np
from sklearn.cluster import KMeans
from PIL import Image

def generate_pattern(image, image_type, color_count, thread_brand):
    if image_type == 'painting':
        return generate_painting_pattern(image, color_count)
    elif image_type == 'icon':
        return generate_icon_pattern(image)
    elif image_type == 'illustration':
        return generate_illustration_pattern(image)
    raise ValueError(f"Unsupported image_type: {image_type}")

def generate_painting_pattern(image, color_count):
    image = np.array(image)
    pixels = image.reshape((-1, 3))

    kmeans = KMeans(n_clusters=color_count).fit(pixels)
    centers = kmeans.cluster_centers_
    labels = kmeans.labels_

    processed_image = centers[labels].reshape(image.shape).astype(np.uint8)
    return Image.fromarray(processed_image)

def generate_icon_pattern(image):
    # The icon pipeline already passes a grayscale PIL image from process_image().
    gray = np.array(image)
    edges = cv2.Canny(gray, 100, 200)
    return Image.fromarray(edges)

def generate_illustration_pattern(image):
    raise NotImplementedError("Illustration mode is not implemented yet.")

