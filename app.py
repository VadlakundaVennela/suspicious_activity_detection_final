from flask import (
    Flask,
    render_template,
    Response,
    request,
    redirect,
    url_for,
    session,
    jsonify
)

import cv2
import numpy as np
import time
from ultralytics import YOLO
from tensorflow.keras.models import load_model


# ============================================================
# FLASK APP
# ============================================================

app = Flask(__name__)
app.secret_key = "secret123"


# ============================================================
# LOGIN
# ============================================================

USERNAME = "admin"
PASSWORD = "1234"


# ============================================================
# LOAD MODELS
# ============================================================

print("Loading YOLO model...")

yolo_model = YOLO("yolov8n.pt")

print("✅ YOLO model loaded")


print("Loading violence detection model...")

model = load_model(
    "model/violence_detection_model.h5"
)

print("✅ Violence model loaded")


# ============================================================
# GLOBAL VARIABLES
# ============================================================

camera = None

CAMERA_INDEX = 0

frame_buffer = []

alerts = []

alert_log = []

loitering_timer = {}


# ============================================================
# ANALYTICS
# ============================================================

analytics = {
    "loitering": 0,
    "violence": 0,
    "weapon": 0,
    "total": 0
}


# ============================================================
# PREPROCESS FRAME FOR VIOLENCE MODEL
# ============================================================

def preprocess_frame(frame):

    resized = cv2.resize(
        frame,
        (64, 64)
    )

    resized = resized.astype(
        np.float32
    ) / 255.0

    return resized


# ============================================================
# CAMERA INITIALIZATION
# ============================================================

def open_camera():

    global camera

    print("===================================")
    print("📷 Starting camera...")
    print("===================================")

    # Try camera indexes 0, 1 and 2
    for index in [0, 1, 2]:

        print(
            f"Trying camera index {index}..."
        )

        # Windows DirectShow
        cap = cv2.VideoCapture(
            index,
            cv2.CAP_DSHOW
        )

        if not cap.isOpened():

            print(
                f"❌ Camera {index} could not be opened"
            )

            cap.release()

            continue

        # Camera resolution
        cap.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            640
        )

        cap.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            480
        )

        # Give camera some time
        time.sleep(1)

        success, frame = cap.read()

        if success and frame is not None:

            print(
                f"✅ Camera working: index {index}"
            )

            print(
                f"Frame size: {frame.shape}"
            )

            camera = cap

            return camera

        print(
            f"❌ Camera {index} opened but frame could not be read"
        )

        cap.release()

    print("===================================")
    print("❌ No working camera found")
    print("===================================")

    return None


# ============================================================
# CREATE CAMERA ERROR FRAME
# ============================================================

def camera_error_frame():

    frame = np.zeros(
        (480, 640, 3),
        dtype=np.uint8
    )

    cv2.putText(
        frame,
        "CAMERA NOT FOUND",
        (150, 210),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    cv2.putText(
        frame,
        "Check Windows camera permission",
        (100, 260),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Then restart the Flask application",
        (110, 300),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    return frame


# ============================================================
# ADD ALERT
# ============================================================

def add_alert(
    message,
    alert_type
):

    global alerts
    global alert_log
    global analytics

    # Prevent same alert from being added
    # continuously on every frame

    current_time = time.time()

    if alert_log:

        last_alert = alert_log[-1]

        if (
            last_alert["message"] == message
            and
            current_time - last_alert["time"] < 5
        ):

            return

    alerts.append(message)

    alert_log.append(
        {
            "message": message,
            "type": alert_type,
            "time": current_time
        }
    )

    analytics[alert_type] += 1

    analytics["total"] += 1


# ============================================================
# LIVE VIDEO GENERATOR
# ============================================================

def generate_frames():

    global camera
    global frame_buffer
    global alerts

    # Open camera if not already open

    if camera is None:

        camera = open_camera()

    # --------------------------------------------------------
    # CAMERA NOT AVAILABLE
    # --------------------------------------------------------

    if camera is None:

        frame = camera_error_frame()

        success, buffer = cv2.imencode(
            ".jpg",
            frame
        )

        if success:

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buffer.tobytes()
                + b"\r\n"
            )

        return

    # --------------------------------------------------------
    # CAMERA LOOP
    # --------------------------------------------------------

    while True:

        success, frame = camera.read()

        if not success or frame is None:

            print(
                "⚠️ Could not read camera frame"
            )

            time.sleep(0.1)

            continue

        # Mirror webcam
        frame = cv2.flip(
            frame,
            1
        )

        # ====================================================
        # YOLO DETECTION
        # ====================================================

        try:

            results = yolo_model(
                frame,
                verbose=False
            )

        except Exception as e:

            print(
                "⚠️ YOLO error:",
                e
            )

            results = []

        # ====================================================
        # PROCESS YOLO RESULTS
        # ====================================================

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                try:

                    cls = int(
                        box.cls[0]
                    )

                    conf = float(
                        box.conf[0]
                    )

                    if conf < 0.50:
                        continue

                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0]
                    )

                    label = yolo_model.names[
                        cls
                    ]

                except Exception:

                    continue

                # =================================================
                # PERSON / LOITERING
                # =================================================

                if label == "person":

                    # Temporary position-based ID
                    #
                    # NOTE:
                    # This is not a true tracking ID.
                    # A proper tracker can be connected later.

                    pid = (
                        f"{x1 // 50}_"
                        f"{y1 // 50}"
                    )

                    if pid not in loitering_timer:

                        loitering_timer[
                            pid
                        ] = time.time()

                    elapsed = (
                        time.time()
                        -
                        loitering_timer[pid]
                    )

                    # 10 second threshold

                    if elapsed > 10:

                        add_alert(
                            "Loitering Detected",
                            "loitering"
                        )

                # =================================================
                # WEAPON
                # =================================================

                # IMPORTANT:
                # Standard YOLOv8n COCO does NOT provide
                # general gun/pistol detection.
                #
                # These classes will work only if your
                # YOLO model contains these class names.

                if label.lower() in [
                    "knife",
                    "gun",
                    "pistol",
                    "weapon"
                ]:

                    add_alert(
                        "Weapon Detected",
                        "weapon"
                    )

                # =================================================
                # DRAW DETECTION BOX
                # =================================================

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                text = (
                    f"{label} "
                    f"{conf:.2f}"
                )

                cv2.putText(
                    frame,
                    text,
                    (
                        x1,
                        max(
                            y1 - 10,
                            20
                        )
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

        # ====================================================
        # VIOLENCE DETECTION
        # ====================================================

        try:

            processed = preprocess_frame(
                frame
            )

            frame_buffer.append(
                processed
            )

            # Keep only last 16 frames

            if len(frame_buffer) > 16:

                frame_buffer.pop(0)

            # Predict when 16 frames available

            if len(frame_buffer) == 16:

                input_data = np.expand_dims(
                    np.array(frame_buffer),
                    axis=0
                )

                prediction = model.predict(
                    input_data,
                    verbose=0
                )

                # Handle common output formats

                if np.asarray(
                    prediction
                ).size > 0:

                    pred = float(
                        np.asarray(
                            prediction
                        ).reshape(-1)[0]
                    )

                    # Violence threshold

                    if pred > 0.70:

                        add_alert(
                            "Violence Detected",
                            "violence"
                        )

        except Exception as e:

            print(
                "⚠️ Violence model error:",
                e
            )

        # ====================================================
        # DISPLAY RECENT ALERTS
        # ====================================================

        y = 30

        # Only display last 5 messages

        for alert in alerts[-5:]:

            cv2.putText(
                frame,
                alert,
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

            y += 30

        # ====================================================
        # DISPLAY SYSTEM STATUS
        # ====================================================

        cv2.putText(
            frame,
            "LIVE CAMERA",
            (10, 470),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        # ====================================================
        # ENCODE FRAME
        # ====================================================

        success, buffer = cv2.imencode(
            ".jpg",
            frame
        )

        if not success:
            continue

        frame_bytes = buffer.tobytes()

        # ====================================================
        # SEND MJPEG FRAME TO BROWSER
        # ====================================================

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame_bytes
            + b"\r\n"
        )


# ============================================================
# HOME
# ============================================================

@app.route("/")
def home():

    return redirect(
        url_for("login")
    )


# ============================================================
# LOGIN
# ============================================================

@app.route(
    "/login",
    methods=["GET", "POST"]
)
def login():

    if request.method == "POST":

        username = request.form.get(
            "username",
            ""
        )

        password = request.form.get(
            "password",
            ""
        )

        if (
            username == USERNAME
            and
            password == PASSWORD
        ):

            session["user"] = USERNAME

            return redirect(
                url_for("dashboard")
            )

        return render_template(
            "login.html",
            error="Invalid username or password"
        )

    return render_template(
        "login.html"
    )


# ============================================================
# DASHBOARD
# ============================================================

@app.route("/dashboard")
def dashboard():

    if "user" not in session:

        return redirect(
            url_for("login")
        )

    return render_template(
        "index.html"
    )


# ============================================================
# LIVE VIDEO
# ============================================================

@app.route("/video")
def video():

    if "user" not in session:

        return redirect(
            url_for("login")
        )

    return Response(
        generate_frames(),
        mimetype=(
            "multipart/x-mixed-replace; "
            "boundary=frame"
        )
    )


# ============================================================
# ANALYTICS API
# ============================================================

@app.route("/stats")
def stats():

    # Convert alert log into browser-friendly format

    logs = []

    for item in alert_log[-10:]:

        logs.append(
            {
                "message": item["message"],
                "type": item["type"],
                "time": item["time"]
            }
        )

    return jsonify(
        {
            "analytics": analytics,
            "logs": logs
        }
    )


# ============================================================
# SIMPLE ALERT API
# ============================================================

@app.route("/alerts")
def get_alerts():

    return jsonify(
        alerts[-10:]
    )


# ============================================================
# LOGOUT
# ============================================================

@app.route("/logout")
def logout():

    session.clear()

    return redirect(
        url_for("login")
    )


# ============================================================
# RELEASE CAMERA
# ============================================================

@app.teardown_appcontext
def release_camera(exception=None):

    # Do not release here.
    #
    # Flask creates application contexts for requests.
    # Releasing the camera here would cause the camera
    # to stop between requests.
    #
    # Camera is intentionally kept alive while Flask runs.

    pass


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    print("")
    print("==========================================")
    print(" Suspicious Activity Detection System")
    print("==========================================")
    print("")
    print("Login:")
    print("Username: admin")
    print("Password: 1234")
    print("")
    print("Starting Flask server...")
    print("")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )