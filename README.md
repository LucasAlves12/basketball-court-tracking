# Basketball Court Tracking

Real-time basketball court tracking and player detection using YOLO with homographic projection to top-down view.

## 🏀 Features

- **Real-time Object Detection**: Detects players, basketball, rim, and shooting actions using YOLOv8
- **Top-Down Court View**: Homographic transformation to visualize player positions from a bird's-eye perspective
- **Interactive ROI Selection**: Click to define the court boundaries for accurate perspective transformation
- **3-Point Line Drawing**: Custom tool to mark the 3-point line on the court
- **Performance Optimization**: Frame skipping mechanism to maintain smooth FPS
- **Live FPS Counter**: Monitor system performance in real-time

## 🎬 Demo

https://github.com/LucasAlves12/basketball-court-tracking/assets/demo.mp4

*Real-time detection and top-down court visualization*

## 🛠️ Technologies

- **Python 3.x**
- **OpenCV**: Computer vision and image processing
- **NumPy**: Numerical operations and array manipulation
- **Ultralytics YOLO**: State-of-the-art object detection
- **Custom trained YOLO model**: Fine-tuned for basketball court detection

### Model Training

For improved YOLO inference and classification accuracy, a custom YOLOv8 model was trained using the [RoboFlow Basketball Computer Vision Model Dataset](https://universe.roboflow.com/ownprojects/basketball-w2xcw). This dataset provides labeled images of basketball games for training object detection models.

## 📋 Requirements

```bash
pip install opencv-python numpy ultralytics
```

## 🚀 Installation

1. Clone the repository:
```bash
git clone https://github.com/LucasAlves12/basketball-court-tracking.git
cd basketball-court-tracking
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Place your video file in the `assets/` folder

4. Ensure the trained model is in the `weights/` folder

## 💻 Usage

Run the main script:
```bash
python main_final.py
```

### Initial Setup

1. **Define Court Boundaries**: Click on the 4 corners of the basketball court in the video
2. **Optional - Mark 3-Point Line**: Press `T` to enable drawing mode and click points along the 3-point arc

### Keyboard Controls

| Key | Action |
|-----|--------|
| `T` | Toggle 3-point line drawing mode |
| `R` | Reset ROI selection |
| `Q` | Quit application |

## 📁 Project Structure

```
basketball-court-tracking/
│
├── main_final.py          # Main application script
├── inferencia_yolo.py     # YOLO inference utilities
├── assets/                # Video files
│   └── 1_3x3.mp4
├── weights/               # Trained model weights
│   ├── best.pt           # Best performing model
│   ├── last.pt
│   └── epoch*.pt
└── yolov8n*.pt           # Pre-trained YOLO models
```

## 🔧 Configuration

Edit the configuration section in `main_final.py`:

```python
VIDEO_PATH = 'assets/1_3x3.mp4'  # Path to your video
MODEL_PATH = 'weights/best.pt'    # Path to trained model
TOP_W, TOP_H = 600, 600           # Top-down view dimensions
SKIP_FRAMES = 1                   # Frame skipping (0=all frames, 1=half, etc.)
```

## 🎯 How It Works

1. **Homography Transformation**: Uses the 4 court corner points to compute a homography matrix that maps the perspective view to a top-down orthogonal view

2. **Object Detection**: YOLOv8 detects:
   - `person` (players) - Green
   - `ball` (basketball) - Orange
   - `rim` (basket) - Red
   - `shot` (shooting action) - Blue

3. **Projection**: Each detected object's base point is transformed using the homography matrix and plotted on the top-down court view

4. **Visualization**: Two windows display:
   - Original video with bounding boxes
   - Top-down court map with projected positions

## 📊 Detection Classes

| Class | Color | Description |
|-------|-------|-------------|
| Person | Green | Basketball players |
| Ball | Orange | Basketball |
| Rim | Red | Basketball hoop |
| Shot | Blue | Shooting action detection |

## 🎓 Academic Context

This project was developed for the Computer Graphics course (2025.2) as a final project demonstrating:
- Computer vision techniques
- Homographic transformations
- Real-time object detection
- Interactive UI development

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest new features
- Submit pull requests

## 📝 License

This project is available under the MIT License.

## 👨‍💻 Author

Lucas Alves

---

⭐ If you found this project useful, please consider giving it a star!
