import cv2
import pickle
import numpy as np
import os

# Start webcam
video = cv2.VideoCapture(0)
facedetect = cv2.CascadeClassifier('data/haarcascade_frontalface_default.xml')

faces_data = []
i = 0

# Take user name
name = input("Enter Your Name: ")

while True:
    ret, frame = video.read()
    if not ret:
        print("Camera not available!")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = facedetect.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        crop_img = frame[y:y+h, x:x+w, :]
        resized_img = cv2.resize(crop_img, (50, 50))

        # Capture up to 100 images, every 10th frame
        if len(faces_data) < 100 and i % 10 == 0:
            faces_data.append(resized_img)

        i += 1
        cv2.putText(frame, str(len(faces_data)), (50, 50),
                    cv2.FONT_HERSHEY_COMPLEX, 1, (50, 50, 255), 1)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (50, 50, 255), 1)

    cv2.imshow("Frame", frame)
    k = cv2.waitKey(1)
    if k == ord('q') or len(faces_data) == 100:
        break

video.release()
cv2.destroyAllWindows()

# Convert list to numpy array
faces_data = np.asarray(faces_data)
faces_data = faces_data.reshape(faces_data.shape[0], -1)  # dynamic reshape

# Make sure 'data' folder exists
os.makedirs('data', exist_ok=True)

# --- Handle Names ---
names_file = 'data/names.pkl'
if not os.path.exists(names_file) or os.path.getsize(names_file) == 0:
    names = []
else:
    with open(names_file, 'rb') as f:
        names = pickle.load(f)
names.extend([name] * faces_data.shape[0])

with open(names_file, 'wb') as f:
    pickle.dump(names, f)

# --- Handle Faces ---
faces_file = 'data/faces.pkl'  # Changed from faces_data.pkl to faces.pkl
if not os.path.exists(faces_file):
    with open(faces_file, 'wb') as f:
        pickle.dump(faces_data, f)
else:
    with open(faces_file, 'rb') as f:
        faces = pickle.load(f)

    # Check if shapes match before appending
    if faces.shape[1] == faces_data.shape[1]:
        faces = np.append(faces, faces_data, axis=0)
        with open(faces_file, 'wb') as f:
            pickle.dump(faces, f)
    else:
        print(f"WARNING: Shape mismatch! Old: {faces.shape}, New: {faces_data.shape}")
        print("Creating new faces data file due to incompatible shapes...")
        # Create new file with current data format
        with open(faces_file, 'wb') as f:
            pickle.dump(faces_data, f)

print(f"Saved {faces_data.shape[0]} face samples for {name}")
