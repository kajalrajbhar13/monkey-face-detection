import cv2
import numpy as np

# Load monkey image (PNG with optional alpha)
monkey_path = "vecteezy_monkey-head-clipart-design-illustration_46339710.png"
monkey = cv2.imread(monkey_path, cv2.IMREAD_UNCHANGED)


if monkey is None:
    raise FileNotFoundError("Could not load monkey image. Expected monkey.jpeg (or monkey.png) in the project folder.")

# Face detection: OpenCV Haar cascade
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam (index 0).")

while True:
    success, frame = cap.read()
    if not success:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    for (x, y, fw, fh) in faces:
        # Compute ROI bounds (clamp to frame)
        y1 = max(0, y)
        y2 = min(frame.shape[0], y + fh)
        x1 = max(0, x)
        x2 = min(frame.shape[1], x + fw)

        if y2 <= y1 or x2 <= x1:
            continue

        roi_h = y2 - y1
        roi_w = x2 - x1

        # Resize monkey image to detection size
        monkey_resized = cv2.resize(monkey, (fw, fh))
        monkey_cropped = monkey_resized[:roi_h, :roi_w]

        # Prepare overlay + mask
        if monkey_cropped.ndim == 3 and monkey_cropped.shape[2] == 4:
            # BGRA: use alpha channel
            b, g, r, a = cv2.split(monkey_cropped)
            overlay = cv2.merge((b, g, r))
            mask = a.astype(np.float32) / 255.0
        else:
            # BGR (e.g., JPEG): heuristic mask from brightness (not transparent)
            overlay = monkey_cropped[:, :, :3]
            overlay_gray = cv2.cvtColor(overlay, cv2.COLOR_BGR2GRAY)
            mask = 1.0 - (overlay_gray.astype(np.float32) / 255.0)

        roi = frame[y1:y2, x1:x2].astype(np.float32)
        for c in range(3):
            roi[:, :, c] = roi[:, :, c] * (1 - mask) + overlay[:, :, c].astype(np.float32) * mask

        frame[y1:y2, x1:x2] = np.clip(roi, 0, 255).astype(np.uint8)

    cv2.imshow("Monkey Face Filter", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()