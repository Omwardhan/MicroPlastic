from ultralytics import YOLO
import cv2
import os

# Load trained model
model = YOLO("best.pt")

# Folder containing images
folder = "images"

# Take input from user
file_name = input("Enter image file name (with extension): ")

# Create full image path
img_path = os.path.join(folder, file_name)

# Check if file exists
if not os.path.exists(img_path):
    print("File not found. Please check the name.")
else:
    # Run prediction
    results = model.predict(img_path)

    for r in results:
        count = len(r.boxes)
        print(f"Microplastic count in {file_name}: {count}")

        # Show image with detections
        img = r.plot()
        cv2.imshow("Detection", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()