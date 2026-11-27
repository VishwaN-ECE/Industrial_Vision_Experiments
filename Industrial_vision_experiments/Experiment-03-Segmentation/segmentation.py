
import cv2

# Read input image
image = cv2.imread("Experiment-03-Segmentation/inputs/input_image.jpeg")

if image is None:
    print("Image not found!")
    exit()

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Apply Gaussian blur
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# Otsu thresholding
otsu_value, otsu = cv2.threshold(
    blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

# Adaptive thresholding
adaptive = cv2.adaptiveThreshold(
    blur,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY_INV,
    11,
    2
)

# Save intermediate outputs
cv2.imwrite("Experiment-03-Segmentation/outputs/grayscale.jpg", gray)

cv2.imwrite("Experiment-03-Segmentation/outputs/blurred.jpg", blur)

# Save final outputs
cv2.imwrite("Experiment-03-Segmentation/outputs/otsu.jpg", otsu)

cv2.imwrite("Experiment-03-segmentation/outputs/adaptive.jpg", adaptive)

# Display results
cv2.imshow("Original Image", image)
cv2.imshow("Grayscale", gray)
cv2.imshow("Blurred Image", blur)
cv2.imshow("Otsu Thresholding", otsu)
cv2.imshow("Adaptive Thresholding", adaptive)

print("Defect segmentation completed!")
print("Otsu threshold value:", otsu_value)
print("All outputs saved successfully!")

cv2.waitKey(0)
cv2.destroyAllWindows()
