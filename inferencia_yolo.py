import cv2
from ultralytics import YOLO
import time

# Carregar modelo YOLO personalizado
yolo_model = YOLO('weights/best.pt')

# Cores para cada classe (BGR)
CLASS_COLORS = {
    'rim': (0, 165, 255),      # Laranja
    'person': (0, 255, 0),     # Verde
    'ball': (0, 255, 255),     # Amarelo
    'shot': (255, 0, 0)        # Azul
}

# Inicializar captura de vídeo
cap = cv2.VideoCapture('assets/16.mp4')

# Variáveis para FPS
prev_time = time.time()
frame_count = 0
skip_frames = 1  # Processa 1 frame a cada 2 (ajuste: 0=todos, 1=metade, 2=1/3)
last_results = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Rotacionar se necessário
    frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    
    # Redimensionar para performance
    frame = cv2.resize(frame, (1136, 640))

    # Detectar objetos (pular frames para melhor performance)
    if frame_count % (skip_frames + 1) == 0:
        yolo_results = yolo_model(frame, conf=0.35, imgsz=640, verbose=False)
        last_results = yolo_results
    else:
        yolo_results = last_results
    
    frame_count += 1
    
    # Desenhar detecções
    if yolo_results is not None and yolo_results[0].boxes is not None:
        for box in yolo_results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            class_name = yolo_model.names[cls]
            
            # Obter cor da classe
            color = CLASS_COLORS.get(class_name.lower(), (255, 255, 255))
            thickness = 2 if class_name.lower() == 'shot' else 2
            
            # Desenhar bounding box e label
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Label com fundo
            label = f'{class_name} {conf:.2f}'
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

    # Calcular e mostrar FPS
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)
    prev_time = curr_time
    
    cv2.putText(frame, f'FPS: {int(fps)}', (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Mostrar vídeo
    cv2.imshow('Inferencia YOLO', frame)

    # Pressione 'q' para sair
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
