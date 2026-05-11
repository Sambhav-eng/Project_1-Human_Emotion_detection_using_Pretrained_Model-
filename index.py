import cv2
import numpy as np

#----------USing a pretrained CNN ----------------#
from tensorflow.keras.models import load_model
model = load_model("emotion_model.h5")


print("OpenCV Version:", cv2.__version__)

# Load cascades
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

cap = cv2.VideoCapture(0)

# -------- FUNCTIONS -------- #

def detect_face(img):
    face_img = img.copy()
    faces = face_cascade.detectMultiScale(face_img, 1.2, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(face_img, (x, y), (x+w, y+h), (255, 255, 255), 2)
        
        # crop face (IMPORTANT for CNN later)
        face_crop = face_img[y:y+h, x:x+w]
        return face_crop

    return None


def detect_eyes(img):
    eye_img = img.copy()
    eyes = eye_cascade.detectMultiScale(eye_img, 1.2, 5)

    for (x, y, w, h) in eyes:
        cv2.rectangle(eye_img, (x, y), (x+w, y+h), (255, 255, 255), 2)

    return eye_img

# -------- MAIN LOOP -------- #

emotion_labels = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.2, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]

        # preprocess
        face = cv2.resize(face, (48, 48))
        face = face / 255.0
        face = face.reshape(1, 48, 48, 1)

        # prediction
        prediction = model.predict(face)
        emotion = emotion_labels[np.argmax(prediction)]

        # draw box + label
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, emotion, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Emotion Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()

#--------------Connecting Face to model ----------------------#
if face is not None:
    face = cv2.resize(face, (48, 48))     # standard size (FER2013)
    face = face / 255.0                  # normalize (0–1)
    face = face.reshape(1, 48, 48, 1)    # batch + channel
    
    prediction = model.predict(face)
    print prediction

#-------------------Using Numpy array to store emotions---------------#
emotion_labels = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
emotion = emotion_labels[np.argmax(prediction)]

#-------------------Shwouing the predicted output on screen -----------------#
cv2.putText(frame, emotion, (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

