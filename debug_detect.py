import main

def run():
    path = "test_face.jpg"
    with open(path, 'rb') as f:
        content = f.read()

    face = main.detect_and_crop_face(content)
    if face is None:
        print("No face detected by detect_and_crop_face()")
        # Additional diagnostics: try Haar cascade directly with different params
        import cv2, os
        img = cv2.imread(path)
        if img is None:
            print("Failed to read image with cv2.imread()")
            return
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        print(f"Cascade path: {cascade_path}")
        print(f"Cascade exists: {os.path.exists(cascade_path)}")
        face_cascade = cv2.CascadeClassifier(cascade_path)
        params = [ (1.1,5), (1.05,4), (1.02,3) ]
        found_any = False
        for (sf, mn) in params:
            faces = face_cascade.detectMultiScale(gray, scaleFactor=sf, minNeighbors=mn, minSize=(30,30))
            print(f"detectMultiScale(scaleFactor={sf}, minNeighbors={mn}) -> {len(faces)} faces")
            if len(faces) > 0:
                found_any = True
                # draw rectangles
                out = img.copy()
                for (x,y,w,h) in faces:
                    cv2.rectangle(out, (x,y), (x+w, y+h), (0,255,0), 2)
                out_path = f"debug_haar_sf{str(sf).replace('.','')}_mn{mn}.jpg"
                cv2.imwrite(out_path, out)
                print(f"Wrote {out_path}")
        if not found_any:
            print("Haar cascade did not detect faces with tested params.")
    else:
        import cv2
        # face is expected in RGB; convert to BGR for saving
        try:
            bgr = cv2.cvtColor(face, cv2.COLOR_RGB2BGR)
        except Exception:
            bgr = face
        out_path = "debug_face.jpg"
        cv2.imwrite(out_path, bgr)
        print(f"Face detected and saved to {out_path}. Shape: {face.shape}")

if __name__ == '__main__':
    run()
