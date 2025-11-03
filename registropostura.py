import cv2
import mediapipe as mp
import csv
import time

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
cap = cv2.VideoCapture(0)

# Crear archivo CSV
with open('dataset_postura.csv', mode='w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(["label"] + [f"x{i}" for i in range(33)] + [f"y{i}" for i in range(33)])

    print("Presiona 'b' para buena postura, 'm' para mala postura, 'ESC' para salir")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            x_vals = [l.x for l in landmarks]
            y_vals = [l.y for l in landmarks]

            cv2.imshow("Captura de datos", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('b'):
                writer.writerow(["buena"] + x_vals + y_vals)
                print("✅ Guardada buena postura")
            elif key == ord('m'):
                writer.writerow(["mala"] + x_vals + y_vals)
                print("⚠️ Guardada mala postura")
            elif key == 27:  # ESC
                break

cap.release()
cv2.destroyAllWindows()
