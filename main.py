import uvicorn
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import numpy as np
import cv2
from PIL import Image
import io
import mediapipe as mp
import os

# Import tflite_runtime if available, otherwise fallback to tensorflow
try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    try:
        import tensorflow.lite as tflite
    except ImportError:
        raise ImportError("Please install tflite-runtime or tensorflow")

app = FastAPI(
    title="Smart Dormitory - Face Extraction API",
    description="API trích xuất vector khuôn mặt sử dụng FaceNet & MediaPipe",
    version="2.0.0"
)

# --- Configuration ---
MODEL_PATH = "mobile_face_net.tflite"
IMG_SIZE = 112

# --- Initialize AI Models ---
# 1. TFLite Interpreter for FaceNet
try:
    interpreter = tflite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    print(f"FaceNet Model loaded successfully from {MODEL_PATH}")
except Exception as e:
    print(f"Error loading TFLite model: {e}")
    interpreter = None

# 2. MediaPipe Face Detection
# We'll create/use MediaPipe detectors locally inside the function if available.
face_detector = None

def detect_and_crop_face(image_bytes: bytes):
    """
    Sử dụng MediaPipe để tìm mặt và cắt lấy vùng mặt.
    """
    # Chuyển bytes sang numpy array để OpenCV xử lý
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    # Try MediaPipe (older `solutions` API)
    try:
        if hasattr(mp, 'solutions'):
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            with mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.6) as detector:
                results = detector.process(img_rgb)
                if results.detections:
                    detection = results.detections[0]
                    bbox = detection.location_data.relative_bounding_box
                    ih, iw, _ = img.shape
                    padding = 0.1
                    x = int((bbox.xmin - padding/2) * iw)
                    y = int((bbox.ymin - padding) * ih)
                    w = int((bbox.width + padding) * iw)
                    h = int((bbox.height + padding) * ih)
                    x, y = max(0, x), max(0, y)
                    w = min(w, iw - x)
                    h = min(h, ih - y)
                    face_crop = img_rgb[y:y+h, x:x+w]
                    return face_crop
    except Exception:
        pass

    # Fallback: OpenCV Haar Cascade
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        # Fallback to local file if OpenCV package data does not include cascades
        if not os.path.exists(cascade_path):
            cascade_path = os.path.join(os.path.dirname(__file__), 'haarcascade_frontalface_default.xml')
        face_cascade = cv2.CascadeClassifier(cascade_path)
        if face_cascade.empty():
            return None
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        if len(faces) == 0:
            return None
        x, y, w, h = faces[0]
        # add small padding
        pad_x = int(0.1 * w)
        pad_y = int(0.1 * h)
        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_y)
        x1 = min(img.shape[1], x + w + pad_x)
        y1 = min(img.shape[0], y + h + pad_y)
        face_rgb = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        return face_rgb
    except Exception:
        return None

def preprocess_face(face_img: np.ndarray):
    """
    Tiền xử lý khuôn mặt theo chuẩn Android (Kotlin):
    1. Resize về 112x112
    2. Normalize (x - 127.5) / 127.5
    """
    # Resize dùng Bilinear Interpolation (Giống Bitmap.createScaledBitmap)
    face_resized = cv2.resize(face_img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)

    # Chuyển sang Float32
    face_array = face_resized.astype(np.float32)

    # Chuẩn hóa về [-1, 1]
    face_normalized = (face_array - 127.5) / 127.5

    # Thêm chiều batch: [1, 112, 112, 3]
    return np.expand_dims(face_normalized, axis=0)

@app.get("/")
def health_check():
    return {"status": "online", "model": "FaceNet v1", "detector": "MediaPipe"}

@app.post("/api/v1/faces/extract")
async def extract_vector(file: UploadFile = File(...)):
    if interpreter is None:
        raise HTTPException(status_code=500, detail="AI Model not initialized")

    try:
        # 1. Đọc nội dung file
        content = await file.read()

        # 2. Detect & Crop mặt
        face_img = detect_and_crop_face(content)
        if face_img is None:
            # Debug: save the raw upload for inspection so callers can see why detection failed
            try:
                os.makedirs("debug_failed", exist_ok=True)
                safe_name = getattr(file, 'filename', 'upload') or 'upload'
                from datetime import datetime
                ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
                out_path = os.path.join("debug_failed", f"failed_{ts}_{safe_name}")
                with open(out_path, 'wb') as out_f:
                    out_f.write(content)
                # Try to confirm it's an image
                try:
                    Image.open(out_path).verify()
                    print(f"Saved failed upload for inspection: {out_path}")
                except Exception:
                    print(f"Saved failed upload (not a valid image?) to: {out_path}")
            except Exception as e:
                print(f"Failed to write debug_failed file: {e}")

            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "message": "No face detected in the image",
                    "data": None
                }
            )

        # 3. Preprocess
        input_data = preprocess_face(face_img)

        # 4. Chạy mô hình TFLite (FaceNet)
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()

        # 5. Lấy kết quả vector 192-D
        output_data = interpreter.get_tensor(output_details[0]['index'])
        vector = output_data.flatten().tolist()

        return {
            "success": True,
            "message": "Extraction successful",
            "data": {
                "vector": vector,
                "vector_length": len(vector)
            }
        }

    except Exception as e:
        print(f"Error during extraction: {e}")
        return JSONResponse(
            status_code=400,
            content={"success": False, "message": f"Server error: {str(e)}", "data": None}
        )

if __name__ == "__main__":
    # Chạy server
    uvicorn.run(app, host="0.0.0.0", port=8000)
