# Python Face Extraction API

Dự án này cung cấp một API inference để trích xuất vector khuôn mặt từ ảnh bằng `FastAPI`, `MediaPipe`/OpenCV và `TensorFlow Lite`.

## Yêu cầu

- Python 3.9+
- virtualenv
- `venv` hoặc môi trường ảo tương tự

## Cài đặt

1. Kích hoạt virtualenv:

```powershell
cd d:\HocTap\LuanVan\python_face_api
.\venv\Scripts\Activate.ps1
```

2. Cài dependencies:

```powershell
pip install -r requirements.txt
```

## Chạy server

```powershell
uvicorn main:app --host 0.0.0.0 --port 8000
```

> Lưu ý: `--host 0.0.0.0` bắt buộc nếu backend hoặc máy khác cần kết nối tới service này.

## Endpoint

- `GET /` - health check
- `POST /api/v1/faces/extract` - trích xuất vector khuôn mặt

### Request

`multipart/form-data` với field `file` chứa ảnh.

### Response thành công

```json
{
  "success": true,
  "message": "Extraction successful",
  "data": {
    "vector": [ ... ],
    "vector_length": 192
  }
}
```

### Response khi không tìm thấy mặt

```json
{
  "success": false,
  "message": "No face detected in the image",
  "data": null
}
```

## Kiểm thử nhanh

Sử dụng `curl`:

```bash
curl -F "file=@test_face.jpg" http://localhost:8000/api/v1/faces/extract
```

Hoặc chạy script test:

```powershell
python test_python_api.py
```

## Debug

- Nếu API trả `400` và thông báo `No face detected in the image`, kiểm tra ảnh có mặt rõ ràng hay không
- Nếu port bị chặn, mở cổng `8000` trên Windows Firewall hoặc tắt tạm thời firewall
- Nếu cần debug thêm, thư mục `debug_failed/` sẽ lưu file upload thất bại (nếu `main.py` đã bật chế độ debug)

## Ghi chú

- File model TFLite `mobile_face_net.tflite` phải có sẵn trong thư mục gốc
- Nếu cần hỗ trợ WebSocket warnings, cài thêm:

```powershell
pip install "uvicorn[standard]"
```
