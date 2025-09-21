from flask import Flask, render_template, request, send_from_directory
from ultralytics import YOLO
import os
from datetime import datetime
import cv2  # for saving annotated images

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'

# Load YOLO models
breed_model = YOLO("mrjay.pt")         # your breed model
check_model = YOLO("yolov8n.pt")       # pre-trained on COCO

@app.route("/", methods=["GET", "POST"])
def index():
    result_img = None
    warning = None

    if request.method == "POST":
        file = request.files['image']
        if file:
            # Save uploaded file
            ts = datetime.now().strftime("%Y%m%d%H%M%S")
            filename = f"{ts}_{file.filename}"
            path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(path)

            # --- Pre-check for cow/ox ---
            check_results = check_model(path)
            detected_classes = [check_model.names[int(box.cls)] for box in check_results[0].boxes]

            if "cow" not in detected_classes and "ox" not in detected_classes:
                warning = "⚠ This image does not appear to contain a cow or buffalo!"
            else:
                # Run breed detection
                results = breed_model(path)
                out_name = f"pred_{filename}"

                # Save annotated image correctly
                img_array = results[0].plot()
                out_path = os.path.join(app.config['UPLOAD_FOLDER'], out_name)
                cv2.imwrite(out_path, img_array)

                result_img = out_name

    return render_template("index.html", result_img=result_img, warning=warning)


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


if __name__ == "__main__":
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    app.run(debug=True, host="127.0.0.1", port=5000)
