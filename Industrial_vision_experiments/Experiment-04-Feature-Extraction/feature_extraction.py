
import cv2

# Read input image
image = cv2.imread("Experiment-04-Feature-Extraction/inputs/input1.jpg")

if image is None:
    print("Image not found!")
    exit()

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# -------------------------
# SIFT Feature Extraction
# -------------------------

# Create SIFT detector
sift = cv2.SIFT_create()

# Detect keypoints and descriptors
sift_keypoints, sift_descriptors = sift.detectAndCompute(gray, None)

# Draw SIFT keypoints
sift_result = cv2.drawKeypoints(
    image,
    sift_keypoints,
    None,
    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
)

# -------------------------
# ORB Feature Extraction
# -------------------------

# Create ORB detector
orb = cv2.ORB_create()

# Detect keypoints and descriptors
orb_keypoints, orb_descriptors = orb.detectAndCompute(gray, None)

# Draw ORB keypoints
orb_result = cv2.drawKeypoints(
    image,
    orb_keypoints,
    None,
    color=(0, 255, 0),
    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
)

# Save outputs
cv2.imwrite("Experiment-04-Feature-Extraction/outputs/grayscale.jpg", gray)

cv2.imwrite("Experiment-04-Feature-Extraction/outputs/sift_features.jpg", sift_result)

cv2.imwrite("Experiment-04-Feature-Extraction/outputs/orb_features.jpg", orb_result)

# Display results
cv2.imshow("Original Image", image)
cv2.imshow("Grayscale Image", gray)
cv2.imshow("SIFT Features", sift_result)
cv2.imshow("ORB Features", orb_result)

# Print number of keypoints
print("SIFT Keypoints:", len(sift_keypoints))
print("ORB Keypoints:", len(orb_keypoints))

print("Feature extraction completed!")
print("All outputs saved successfully!")

cv2.waitKey(0)
cv2.destroyAllWindows()
