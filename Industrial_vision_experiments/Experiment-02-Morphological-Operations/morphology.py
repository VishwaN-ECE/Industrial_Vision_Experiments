
import cv2

image = cv2.imread("Experiment-02-Morphological-Operations/inputs/input.png")

if image is None:
    print("Image not found!")
    exit()

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

_, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)


closing = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

cv2.imwrite("Experiment-02-Morphological-Operations/outputs/grayscale.jpg", gray)
cv2.imwrite("Experiment-02-Morphological-Operations/outputs/binary.jpg", binary)
cv2.imwrite("Experiment-02-Morphological-Operations/outputs/opening.jpg", opening)
cv2.imwrite("Experiment-02-Morphological-Operations/outputs/closing.jpg", closing)

# Display results
cv2.imshow("Original Image", image)
cv2.imshow("Grayscale", gray)
cv2.imshow("Binary Image", binary)
cv2.imshow("Opening", opening)
cv2.imshow("Closing", closing)

print("Morphological operations completed!")
print("All outputs saved successfully!")

cv2.waitKey(0)
cv2.destroyAllWindows()
