import cv2
import mediapipe as mp
import numpy as np
import time
import os

# ===============================
# CONFIG
# ===============================
FRAMES_PER_GESTURE = 80   # jumlah frame otomatis per gesture
DATASET_FILE = "dataset.csv"

# ===============================
# PREPARE MEDIAPIPE
# ===============================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# ===============================
# LOAD OLD DATASET IF EXISTS
# ===============================
if os.path.exists(DATASET_FILE):
    dataset = np.loadtxt(DATASET_FILE, delimiter=",")
    dataset = dataset.tolist()  # convert to list
else:
    dataset = []


# ===============================
# CAMERA START
# ===============================
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

recording = False
current_label = None
frame_count = 0

print("\n====================================")
print("   DATASET CAPTURE READY")
print("====================================")
print("Tekan angka 1–6 untuk mulai record gesture.")
print("Setiap gesture otomatis direkam selama", FRAMES_PER_GESTURE, "frame.")
print("Tekan Q untuk keluar.\n")


while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ===============================
    # MIRROR CAMERA (kayak cermin)
    # ===============================
    frame = cv2.flip(frame, 1)

    imgRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(imgRGB)

    landmarks = None

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:

            # Ambil semua landmark
            h, w, c = frame.shape
            lm_list = []

            for lm in handLms.landmark:
                lm_list.append(lm.x)
                lm_list.append(lm.y)
                lm_list.append(lm.z)

            landmarks = lm_list

            # gambar landmark
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

    # ===============================
    # RECORDING LOGIC
    # ===============================
    if recording:
        cv2.putText(frame, f"Recording Gesture {current_label}  ({frame_count}/{FRAMES_PER_GESTURE})",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        if landmarks is not None:
            row = landmarks + [current_label]
            dataset.append(row)
            frame_count += 1

        # Stop otomatis jika cukup
        if frame_count >= FRAMES_PER_GESTURE:
            recording = False
            frame_count = 0

            # Save file
            np.savetxt(DATASET_FILE, np.array(dataset), delimiter=",")
            print(f"[✔] Gesture {current_label} selesai direkam & disimpan!")

    else:
        cv2.putText(frame, "Press 1-6 to Record | Press Q to Quit",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # ===============================
    # KEYBOARD INPUT
    # ===============================
    key = cv2.waitKey(1)

    if key == ord('q') or key == ord('Q'):
        break

    # tombol 1–6 untuk memilih gesture
    if key in [ord('1'), ord('2'), ord('3'), ord('4'), ord('5'), ord('6')]:
        current_label = int(chr(key))
        recording = True
        frame_count = 0
        print(f"[+] Mulai record gesture {current_label}")

    # tampilkan frame
    cv2.imshow("Capture Dataset", frame)

cap.release()
cv2.destroyAllWindows()

print("\n====================================")
print("  DONE — Semua dataset tersimpan!")
print("====================================\n")
