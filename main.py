import cv2
import time
import numpy as np
from ultralytics import YOLO
import pyttsx3
import tensorflow as tf
import os

# ==============================
# VERIFICAR ARCHIVOS NECESARIOS
# ==============================
if not os.path.exists("keras_model.h5"):
    print("No se encontró keras_model.h5")
    exit()

if not os.path.exists("labels.txt"):
    print("No se encontró labels.txt")
    exit()

# ==============================
# CARGAR MODELOS
# ==============================

# Modelo YOLO (objetos)
model_objects = YOLO("yolov8n.pt")

# Modelo Teachable Machine (billetes)
model_tm = tf.keras.models.load_model("keras_model.h5", compile=False)
class_names = [line.strip() for line in open("labels.txt", "r")]

# ==============================
# CONFIGURAR VOZ
# ==============================
engine = pyttsx3.init()
engine.setProperty('rate', 170)

def speak(text):
    print(text)
    engine.say(text)
    engine.runAndWait()

# Control de repetición de mensajes
last_spoken = {}
cooldown = 4  # segundos

# ==============================
# FUNCIÓN DETECTAR BILLETE
# ==============================
def detectar_billete(frame):
    img = cv2.resize(frame, (224, 224))
    img = np.asarray(img)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model_tm.predict(img, verbose=0)
    index = np.argmax(prediction)
    class_name = class_names[index]
    confidence = prediction[0][index]

    if confidence > 0.85 and class_name != "no_es_billete":
        return class_name

    return None

# ==============================
# INICIAR CÁMARA
# ==============================

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # importante en Windows

if not cap.isOpened():
    print("Error al abrir la cámara")
    exit()

print("Asistente visual iniciado. Presiona 'q' para salir.")

# ==============================
# LOOP PRINCIPAL
# ==============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_area = frame.shape[0] * frame.shape[1]

    # ===== DETECCIÓN DE OBJETOS (YOLO) =====
    results = model_objects(frame, verbose=False)
    detected_now = []

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = model_objects.names[cls_id]

            x1, y1, x2, y2 = box.xyxy[0]
            box_area = (x2 - x1) * (y2 - y1)
            proximity_ratio = box_area / frame_area

            detected_now.append(label)

            if proximity_ratio > 0.25:
                current_time = time.time()
                if label not in last_spoken or current_time - last_spoken[label] > cooldown:
                    speak(f"Cuidado, {label} muy cerca")
                    last_spoken[label] = current_time

    # Anunciar objetos detectados
    for obj in set(detected_now):
        current_time = time.time()
        if obj not in last_spoken or current_time - last_spoken[obj] > cooldown:
            speak(f"Veo {obj}")
            last_spoken[obj] = current_time

    # ===== DETECCIÓN DE BILLETES =====
    billete = detectar_billete(frame)

    if billete:
        current_time = time.time()
        if billete not in last_spoken or current_time - last_spoken[billete] > cooldown:
            speak(f"Billete de {billete}")
            last_spoken[billete] = current_time

    # Mostrar cámara
    cv2.imshow("Asistente Visual", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ==============================
# CERRAR
# ==============================
cap.release()
cv2.destroyAllWindows()
