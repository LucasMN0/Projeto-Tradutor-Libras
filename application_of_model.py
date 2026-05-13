import pickle
import sys
import os
from picamera2 import Picamera2
import cv2
import mediapipe as mp
import numpy as np
import time
from collections import Counter
import RPi.GPIO as GPIO

sys.path.insert(1, "./models")
from models.LibrasModel import LibrasModel

# --- GPIO ---
BUTTON_PIN = 17
GPIO.setmode(GPIO.BCM)
GPIO.setup(BUTTON_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)

# --- VARIÁVEIS GLOBAIS ---
picam2 = None
output_file = None
COOLDOWN_SECONDS = 2.0
last_write_time = time.time()
last_predicted_char = ""
BUFFER_SIZE = 10
prediction_buffer = []
capturing = False
W, H = 640, 480


def closeApp(exitCode):
    GPIO.cleanup()
    if picam2 is not None:
        picam2.stop()
    if output_file is not None:
        output_file.close()
    cv2.destroyAllWindows()
    sys.exit(exitCode)


def button_callback(channel):
    global capturing, prediction_buffer, last_predicted_char, last_write_time
    capturing = not capturing
    prediction_buffer = []
    last_predicted_char = ""
    last_write_time = time.time()
    status = "INICIADA" if capturing else "PAUSADA"
    print(f">>> Captura {status} <<<", flush=True)


GPIO.add_event_detect(BUTTON_PIN, GPIO.FALLING, callback=button_callback, bouncetime=300)

# --- MODELO ---
WORKING_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(WORKING_DIR, "models/best_model.sav")
try:
    base_model = pickle.load(open(model_path, 'rb'))
    model = LibrasModel(base_model, has_z=False)
    print("Modelo carregado.")
except FileNotFoundError:
    print(f"Erro: modelo não encontrado em {model_path}")
    closeApp(1)


def predict(hand_landmarks, results_mp):
    data_aux = []
    x_min = x_max = hand_landmarks.landmark[0].x
    y_min = y_max = hand_landmarks.landmark[0].y

    for lm in hand_landmarks.landmark:
        data_aux.extend([lm.x, lm.y, lm.z])
        x_min = min(x_min, lm.x)
        x_max = max(x_max, lm.x)
        y_min = min(y_min, lm.y)
        y_max = max(y_max, lm.y)

    x1 = int(x_min * W) - 20
    y1 = int(y_min * H) - 20
    x2 = int(x_max * W) + 20
    y2 = int(y_max * H) + 20

    hand_index = results_mp.multi_hand_landmarks.index(hand_landmarks)
    hand_label = results_mp.multi_handedness[hand_index].classification[0].label
    data_aux.append(hand_label == "Left")

    predicted_character = model.predict(np.array([data_aux]))[0]
    return predicted_character, (x1, y1), (x2, y2)


# --- CÂMERA ---
try:
    picam2 = Picamera2()
    config = picam2.create_video_configuration(main={"size": (W, H), "format": "RGB888"})
    picam2.configure(config)
    picam2.start()
    print("Câmera iniciada.")
except Exception as e:
    print(f"Erro ao inicializar câmera: {e}")
    closeApp(1)

# --- ARQUIVO DE SAÍDA ---
timestamp = time.strftime("%Y%m%d_%H%M%S")
file_path = os.path.join(WORKING_DIR, f"output_libras_{timestamp}.txt")
try:
    output_file = open(file_path, 'w', encoding='utf-8')
    print(f"Salvando em: {file_path}")
except IOError as e:
    print(f"Erro ao abrir arquivo: {e}")
    closeApp(1)

# --- MEDIAPIPE ---
cv2.namedWindow("Tradutor de Libras", cv2.WND_PROP_FULLSCREEN)
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

print("\n=== Pronto! Pressione o botão para iniciar/pausar. 'q' para sair. ===\n")

# --- LOOP PRINCIPAL ---
while cv2.waitKeyEx(1) != 113:
    frame_rgb = picam2.capture_array()
    if frame_rgb is None:
        continue

    frame = np.ascontiguousarray(frame_rgb[:, :, ::-1])

    status_text = "CAPTURANDO" if capturing else "PAUSADO - Pressione o botao"
    status_color = (0, 200, 0) if capturing else (0, 0, 255)
    cv2.putText(frame, status_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2, cv2.LINE_AA)

    if capturing:
        results = hands.process(frame_rgb)

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            predicted_character, p1, p2 = predict(hand_landmarks, results)

            prediction_buffer.append(predicted_character)
            if len(prediction_buffer) > BUFFER_SIZE:
                prediction_buffer.pop(0)

            if len(prediction_buffer) == BUFFER_SIZE:
                counts = Counter(prediction_buffer)
                stable_character, count = counts.most_common(1)[0]

                if stable_character != last_predicted_char and count >= (BUFFER_SIZE / 2):
                    current_time = time.time()
                    if (current_time - last_write_time) >= COOLDOWN_SECONDS:
                        output_file.write(stable_character)
                        output_file.flush()
                        last_predicted_char = stable_character
                        last_write_time = current_time
                        prediction_buffer = []
                        print(f"Letra registrada: {stable_character}", flush=True)

                display_character = stable_character
            else:
                display_character = predicted_character

            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )

            x1, y1 = max(0, p1[0]), max(0, p1[1])
            x2, y2 = min(W, p2[0]), min(H, p2[1])
            box_color = (0, 0, 255) if (time.time() - last_write_time) < COOLDOWN_SECONDS else (0, 0, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 4)
            cv2.putText(frame, display_character, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3, cv2.LINE_AA)

    if not cv2.getWindowProperty("Tradutor de Libras", cv2.WND_PROP_VISIBLE):
        break

    cv2.imshow("Tradutor de Libras", frame)

closeApp(0)
