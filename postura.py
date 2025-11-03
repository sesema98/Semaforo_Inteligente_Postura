import cv2
import mediapipe as mp
import math
import os
import platform
import numpy as np

# --- CONFIGURACIÓN ---
ANGULO_BUENA = 155
ANGULO_REGULAR = 150
ANGULO_MALA = 145
FRAMES_ALERTA = 25
# ----------------------

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# Buscar cámara disponible automáticamente
def get_camera_index():
    for i in range(5):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            cap.release()
            return i
    return 0

# Calcular ángulo entre tres puntos
def calcular_angulo(a, b, c):
    angulo = math.degrees(
        math.atan2(c.y - b.y, c.x - b.x) - math.atan2(a.y - b.y, a.x - b.x)
    )
    angulo = abs(angulo)
    if angulo > 180:
        angulo = 360 - angulo
    return angulo

# Suavizado de valores (filtro simple)
class Suavizador:
    def __init__(self, tamaño=5):
        self.valores = []
        self.tamaño = tamaño
    def agregar(self, valor):
        self.valores.append(valor)
        if len(self.valores) > self.tamaño:
            self.valores.pop(0)
    def promedio(self):
        return np.mean(self.valores) if self.valores else 0

# --- Inicialización ---
camera_index = get_camera_index()
cap = cv2.VideoCapture(camera_index)
contador_mala_postura = 0
suavizador = Suavizador(tamaño=7)

# --- Bucle principal ---
with mp_pose.Pose(min_detection_confidence=0.7, min_tracking_confidence=0.7) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Procesar imagen
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = pose.process(image)

        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        height, width, _ = image.shape

        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark

            # Puntos clave de ambos lados
            ls = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
            rs = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
            lh = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
            rh = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]
            le = landmarks[mp_pose.PoseLandmark.LEFT_EAR.value]
            re = landmarks[mp_pose.PoseLandmark.RIGHT_EAR.value]

            # Calcular ángulos para ambos lados
            ang_izq = calcular_angulo(lh, ls, le)
            ang_der = calcular_angulo(rh, rs, re)
            angulo_promedio = (ang_izq + ang_der) / 2

            suavizador.agregar(angulo_promedio)
            angulo_suavizado = suavizador.promedio()

            # Calcular inclinación de cabeza
            inclinacion_cabeza = abs(le.y - re.y) * height

            # Mostrar ángulos
            cv2.putText(image, f"Angulo promedio: {int(angulo_suavizado)}°", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

            # Clasificación según ángulo y estabilidad
            if angulo_suavizado >= ANGULO_BUENA:
                estado = "Buena postura"
                color = (0, 255, 0)
                contador_mala_postura = 0
            elif ANGULO_REGULAR <= angulo_suavizado < ANGULO_BUENA:
                estado = "Postura regular"
                color = (0, 255, 255)
                contador_mala_postura = 0
            elif ANGULO_MALA <= angulo_suavizado < ANGULO_REGULAR:
                estado = "Mala postura"
                color = (0, 140, 255)
                contador_mala_postura += 1
            else:
                estado = "Muy mala postura"
                color = (0, 0, 255)
                contador_mala_postura += 2

            # Barra de nivel visual
            nivel = np.interp(angulo_suavizado, [120, 170], [0, 300])
            cv2.rectangle(image, (width - 60, 400), (width - 30, 100), (50, 50, 50), 3)
            cv2.rectangle(image, (width - 60, int(400 - nivel)), (width - 30, 400), color, -1)
            cv2.putText(image, "Postura", (width - 130, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Alerta por postura mantenida
            if contador_mala_postura > FRAMES_ALERTA:
                if platform.system() == "Darwin":
                    os.system('say "Corrige tu postura"')
                elif platform.system() == "Windows":
                    import winsound
                    winsound.Beep(800, 250)
                contador_mala_postura = 0

            # Mostrar estado
            cv2.putText(image, estado, (30, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

            # Dibuja esqueleto
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        # Mostrar ventana
        cv2.imshow("Detector de Postura IA Mejorado", image)

        if cv2.waitKey(5) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()
