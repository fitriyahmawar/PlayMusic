import cv2
import mediapipe as mp
import joblib
import pygame
import os
import random
import time

# ===========================
# LOAD MODEL
# ===========================
knn = joblib.load("gesture_knn_model.pkl")

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# ===========================
# MUSIC SETUP
# ===========================
MUSIC_FOLDER = "C:/Users/HP/Music"
songs = [os.path.join(MUSIC_FOLDER, f) for f in os.listdir(MUSIC_FOLDER)
         if f.endswith(".mp3")]

if len(songs) == 0:
    raise Exception("Tidak ada file .mp3 di folder Music!")

current_index = random.randint(0, len(songs) - 1)

pygame.init()
pygame.mixer.init()

def play_song():
    global current_index
    pygame.mixer.music.load(songs[current_index])
    pygame.mixer.music.play()

def next_song():
    global current_index
    current_index = (current_index + 1) % len(songs)
    play_song()

def prev_song():
    global current_index
    current_index = (current_index - 1) % len(songs)
    play_song()

# Mulai lagu pertama
play_song()

# ===========================
# GESTURE CONTROL
# ===========================
gesture_text = {
    1: "PLAY",
    2: "PAUSE",
    3: "NEXT",
    4: "PREVIOUS",
    5: "VOL UP",
    6: "VOL DOWN"
}

cap = cv2.VideoCapture(0)

# Untuk mencegah aksi berulang terus-menerus
last_action_time = 0
action_delay = 0.7  # detik, delay antar gesture yang sama

last_pred = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ===========================
    # Mirror camera (cermin)
    # ===========================
    frame = cv2.flip(frame, 1)

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            lm_list = []
            for lm in handLms.landmark:
                lm_list.extend([lm.x, lm.y, lm.z])

            # Pastikan panjang lm_list sesuai model (misal 63 fitur)
            if len(lm_list) != 63:
                continue

            pred = knn.predict([lm_list])[0]

            current_time = time.time()
            if pred != last_pred or (current_time - last_action_time) > action_delay:

                if pred == 1:  # PLAY
                    pygame.mixer.music.unpause()
                elif pred == 2:  # PAUSE
                    pygame.mixer.music.pause()
                elif pred == 3:  # NEXT
                    next_song()
                elif pred == 4:  # PREVIOUS
                    prev_song()
                elif pred == 5:  # VOL UP
                    vol = pygame.mixer.music.get_volume()
                    pygame.mixer.music.set_volume(min(vol + 0.1, 1.0))
                elif pred == 6:  # VOL DOWN
                    vol = pygame.mixer.music.get_volume()
                    pygame.mixer.music.set_volume(max(vol - 0.1, 0.0))

                last_action_time = current_time
                last_pred = pred

            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

            cv2.putText(frame, f"Gesture: {gesture_text.get(pred, 'UNKNOWN')}", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.putText(frame, f"Now Playing: {os.path.basename(songs[current_index])}",
                (10, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    cv2.imshow("Gesture Music Control", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
