import cv2
import numpy as np
import time
from ultralytics import YOLO

# ===============================
# CONFIGURAÇÕES
# ===============================
VIDEO_PATH = 'assets/1_3x3.mp4'
MODEL_PATH = 'weights/best.pt'

TOP_W, TOP_H = 600, 600
SKIP_FRAMES = 1  # 0 = todos os frames | 1 = metade | 2 = 1/3 ...

# ===============================
# VARIÁVEIS GLOBAIS
# ===============================
roi_points = []
roi_polygon = []
selecting_roi = True

three_pt_points = []
drawing_three = False

H = None
frame_count = 0
last_results = None

# ===============================
# CALLBACK DO MOUSE
# ===============================
def mouse_callback(event, x, y, flags, param):
    global roi_points, roi_polygon, selecting_roi
    global three_pt_points, drawing_three, H

    if event == cv2.EVENT_LBUTTONDOWN:

        # ROI da quadra
        if selecting_roi:
            roi_points.append((x, y))
            print(f"ROI ponto {len(roi_points)}: {x, y}")

            if len(roi_points) == 4:
                roi_polygon = roi_points.copy()
                selecting_roi = False

                src = np.array(roi_polygon, dtype=np.float32)
                dst = np.array([
                    [0, 0],
                    [TOP_W, 0],
                    [TOP_W, TOP_H],
                    [0, TOP_H]
                ], dtype=np.float32)

                H, _ = cv2.findHomography(src, dst)
                print("Homografia calculada")

        # Linha de 3 pontos (curva)
        elif drawing_three:
            three_pt_points.append((x, y))
            print(f"3PT ponto: {x, y}")

# ===============================
# INICIALIZAÇÃO
# ===============================
yolo = YOLO(MODEL_PATH)
yolo.to('cpu')

cap = cv2.VideoCapture(VIDEO_PATH)

cv2.namedWindow('Video')
cv2.setMouseCallback('Video', mouse_callback)

prev_time = time.time()

# ===============================
# LOOP PRINCIPAL
# ===============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1136, 640))
    display = frame.copy()

    # ===============================
    # DESENHO DA ROI / LINHA 3PT
    # ===============================
    for p in roi_points:
        cv2.circle(display, p, 6, (0, 0, 255), -1)

    if len(roi_points) >= 2:
        cv2.polylines(display, [np.array(roi_points)], False, (0, 255, 255), 2)

    if len(roi_points) == 4:
        cv2.polylines(display, [np.array(roi_points)], True, (0, 255, 255), 2)

    if len(three_pt_points) >= 2:
        cv2.polylines(display, [np.array(three_pt_points)], False, (255, 0, 255), 2)

    if selecting_roi:
        cv2.putText(display, 'Clique nos 4 cantos da quadra',
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 0, 255), 2)
    elif drawing_three:
        cv2.putText(display, 'Desenhando linha de 3 pontos (T para sair)',
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 0, 255), 2)

    # ===============================
    # YOLO COM SKIP FRAMES
    # ===============================
    if not selecting_roi and H is not None:
        if frame_count % (SKIP_FRAMES + 1) == 0:
            results = yolo(frame, conf=0.35, imgsz=640, verbose=False)[0]
            last_results = results
        else:
            results = last_results
        frame_count += 1
    else:
        results = None

    # ===============================
    # MAPA TOP-DOWN
    # ===============================
    top_view = np.zeros((TOP_H, TOP_W, 3), dtype=np.uint8)
    top_view[:] = (30, 30, 30)
    cv2.rectangle(top_view, (0, 0), (TOP_W - 1, TOP_H - 1), (255, 255, 255), 2)

    # Linha de 3 pontos no top-down
    if H is not None and len(three_pt_points) >= 2:
        pts = np.array(three_pt_points, np.float32).reshape(-1, 1, 2)
        proj = cv2.perspectiveTransform(pts, H)
        cv2.polylines(top_view, [proj.astype(np.int32)], False, (255, 0, 255), 2)

    # ===============================
    # PROCESSAR DETECÇÕES
    # ===============================
    if results and results.boxes is not None:
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0])
            name = yolo.names[cls]

            if name == 'person':
                px, py = int((x1 + x2) / 2), y2
                color, radius = (0, 255, 0), 6

            elif name == 'rim':
                px, py = int((x1 + x2) / 2), y2
                color, radius = (0, 0, 255), 10

            elif name == 'ball':
                px, py = int((x1 + x2) / 2), y2
                color, radius = (0, 165, 255), 5

            elif name == 'shot':
                px, py = int((x1 + x2) / 2), y2
                color, radius = (255, 0, 0), 8

            else:
                continue

            pt = np.array([[[px, py]]], dtype=np.float32)
            proj = cv2.perspectiveTransform(pt, H)
            tx, ty = int(proj[0][0][0]), int(proj[0][0][1])

            if 0 <= tx < TOP_W and 0 <= ty < TOP_H:
                cv2.circle(top_view, (tx, ty), radius, color, -1)

            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
            cv2.circle(display, (px, py), 4, color, -1)

    # ===============================
    # FPS
    # ===============================
    curr_time = time.time()
    fps = int(1 / (curr_time - prev_time))
    prev_time = curr_time

    cv2.putText(display, f'FPS: {fps}',
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2)

    # ===============================
    # EXIBIÇÃO
    # ===============================
    cv2.imshow('Video', display)
    cv2.imshow('Top View - Quadra', top_view)

    # ===============================
    # CONTROLES
    # ===============================
    key = cv2.waitKey(1) & 0xFF

    if key == ord('t'):
        drawing_three = not drawing_three
        print("Linha de 3 pontos:", "ON" if drawing_three else "OFF")

    if key == ord('r'):
        roi_points.clear()
        roi_polygon.clear()
        selecting_roi = True
        H = None
        print("Reset ROI")

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
