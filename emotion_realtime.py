import cv2
from deepface import DeepFace

# OpenCV window
window_name = "Emotion Detection"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, 800, 600)

cam = cv2.VideoCapture(0)
fullscreen = False

# Load Haarcascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

while True:
    ret, frame = cam.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    for (x, y, w, h) in faces:
        face_img = frame[y:y+h, x:x+w]

        try:
            # Analyze emotion on the detected face
            result = DeepFace.analyze(face_img, actions=['emotion'], enforce_detection=False)
            dominant_emotion = result[0]['dominant_emotion']
            confidence = result[0]['emotion'][dominant_emotion]

            # Draw red rectangle around face
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)

            # Display emotion + confidence above the face
            text = f"{dominant_emotion} ({confidence:.1f}%)"
            cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 0, 255), 2)
        except Exception as e:
            pass

    cv2.imshow(window_name, frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # Esc key
        break
    elif key == ord('f'):  # toggle fullscreen
        fullscreen = not fullscreen
        if fullscreen:
            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)

cam.release()
cv2.destroyAllWindows()
