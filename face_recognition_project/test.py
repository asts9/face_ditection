from sklearn.neighbors import KNeighborsClassifier
import cv2
import pickle
import numpy as np
import os
import csv
import time
from datetime import datetime
from win32com.client import Dispatch

def speak(text):
    voice = Dispatch("SAPI.SpVoice")
    voice.Speak(text)

# Load Haar Cascade
facedetect = cv2.CascadeClassifier('data/haarcascade_frontalface_default.xml')

# ---- SAFE LOADING ----
names_file = 'data/names.pkl'
faces_file = 'data/faces.pkl'  # Changed from faces_data.pkl to faces.pkl

if not os.path.exists(names_file) or os.path.getsize(names_file) == 0:
    print("Error: names.pkl is missing or empty!")
    LABELS = []
else:
    with open(names_file, 'rb') as f:
        LABELS = pickle.load(f)

if not os.path.exists(faces_file) or os.path.getsize(faces_file) == 0:
    print("Error: faces.pkl is missing or empty!")
    FACES = np.empty((0, 7500))  # fallback empty
else:
    with open(faces_file, 'rb') as f:
        FACES = pickle.load(f)

# Check if we have valid data
if len(LABELS) == 0 or FACES.shape[0] == 0:
    raise ValueError("No valid face data found. Please add faces first!")

print('Shape of Faces matrix --> ', FACES.shape)

# Train KNN model
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(FACES, LABELS)

# Prepare background
imgBackground = cv2.imread("background.png")
if imgBackground is None:
    print("Warning: background.png not found! Displaying only webcam feed.")
    use_background = False
else:
    use_background = True

# Column names for CSV
COL_NAMES = ['NAME', 'TIME']

# Start webcam
video = cv2.VideoCapture(0)

while True:
    ret, frame = video.read()
    if not ret:
        print("Camera not available!")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = facedetect.detectMultiScale(gray, 1.3, 5)

    attendance = None
    for (x, y, w, h) in faces:
        crop_img = frame[y:y+h, x:x+w, :]
        resized_img = cv2.resize(crop_img, (50, 50)).flatten().reshape(1, -1)
        output = knn.predict(resized_img)

        ts = time.time()
        date = datetime.fromtimestamp(ts).strftime("%d-%m-%Y")
        timestamp = datetime.fromtimestamp(ts).strftime("%H:%M-%S")
        exist = os.path.isfile(f"Attendance/Attendance_{date}.csv")

        # Draw
        cv2.rectangle(frame, (x, y), (x+w, y+h), (50, 50, 255), 2)
        cv2.rectangle(frame, (x, y-40), (x+w, y), (50, 50, 255), -1)
        cv2.putText(frame, str(output[0]), (x, y-15),
                    cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 1)

        attendance = [str(output[0]), str(timestamp)]

    # Display
    if use_background:
        imgBackground[162:162+480, 55:55+640] = frame
        cv2.imshow("Frame", imgBackground)
    else:
        cv2.imshow("Frame", frame)

    k = cv2.waitKey(1)
    if k == ord('o') and attendance:
        # Speak feedback
        speak("Attendance Taken")
        time.sleep(2)

        os.makedirs("Attendance", exist_ok=True)  # Ensure folder exists
        csv_path = f"Attendance/Attendance_{date}.csv"
        with open(csv_path, "a", newline="") as csvfile:
            writer = csv.writer(csvfile)
            if not exist:
                writer.writerow(COL_NAMES)
            writer.writerow(attendance)

    if k == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
