import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read the input image
image = cv2.imread("lesion.jpg")
if image is None:
    print("Image not found. Check the file name and path.")
    exit()

# Convert image from BGR to HSV color space
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# Define HSV range for darker lesion areas
lower = np.array([0, 30, 0])
upper = np.array([179, 255, 130])

# Create mask for lesion region
mask = cv2.inRange(hsv, lower, upper)

# Apply mask on original image
result = cv2.bitwise_and(image, image, mask=mask)

# Display the result
plt.subplot(1, 3, 1)
plt.title("Original Image")
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

plt.subplot(1, 3, 2)
plt.title("Mask")
plt.imshow(mask, cmap='gray')

plt.subplot(1, 3, 3)
plt.title("Detected Lesion")
plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))

plt.show()
