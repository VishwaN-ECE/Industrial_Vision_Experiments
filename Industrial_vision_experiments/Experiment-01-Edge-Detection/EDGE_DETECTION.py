
import cv2

# Read image
image = cv2.imread("lena.jpg")

if image is None:
    print("Image not found!")
    exit()

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)


sobel_x = cv2.convertScaleAbs(sobel_x)
sobel_y = cv2.convertScaleAbs(sobel_y)

sobel = cv2.addWeighted(sobel_x, 0.5, sobel_y, 0.5, 0)

canny = cv2.Canny(gray, 50, 150)


cv2.imwrite("intermediate/grayscale.jpg", gray)
cv2.imwrite("intermediate/sobel_x.jpg", sobel_x)
cv2.imwrite("intermediate/sobel_y.jpg", sobel_y)


cv2.imwrite("outputs/sobel_edges.jpg", sobel)
cv2.imwrite("outputs/canny_edges.jpg", canny)

cv2.imshow("Original Image", image)
cv2.imshow("Grayscale", gray)
cv2.imshow("Sobel X", sobel_x)
cv2.imshow("Sobel Y", sobel_y)
cv2.imshow("Sobel Final", sobel)
cv2.imshow("Canny Final", canny)

print("Edge detection completed!")
print("Intermediate and final outputs saved.")

cv2.waitKey(0)
cv2.destroyAllWindows()
