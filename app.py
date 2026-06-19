from flask import Flask, render_template, request, jsonify, Response, send_from_directory
import cv2
import numpy as np
import pandas as pd
from datetime import datetime
from collections import defaultdict, deque
import time
import os
import threading
import uuid
import atexit
import json

from backend.storage_utils import load_embeddings_json, save_unknown_embedding, get_all_unknowns, approve_unknown, save_attendance_csv, UNKNOWN_FACES_DIR
from backend.face_utils import detect_faces, is_face_quality_good
from backend.embedding_utils import get_embedding, match_face

# Global detection logs
detection_logs = deque(maxlen=50)

# Defer heavy imports to avoid startup hangs
print("Initializing Flask app (deferred heavy imports)...")
app = Flask(__name__)

# Global variables - will be initialized when needed
known_embeddings = None
_ml_initialized = False

def initialize_ml_components():
    """Initialize ML components on first use"""
    global known_embeddings, _ml_initialized

    if _ml_initialized:
        return  # Already initialized

    print("Loading ML components...")

    try:
        # Import heavy modules here
        from backend.storage_utils import load_embeddings_json
        from backend.face_utils import detect_faces, is_face_quality_good
        from backend.embedding_utils import get_embedding, match_face

        # Load components
        known_embeddings = load_embeddings_json()
        _ml_initialized = True

        print(f"ML components loaded successfully - {len(known_embeddings)} known faces")

    except Exception as e:
        print(f"Error loading ML components: {e}")
        # Provide fallbacks
        known_embeddings = {}
        _ml_initialized = True

# Global attendance tracking
attendance = {}
frame_buffer = defaultdict(lambda: deque(maxlen=10))
out_timer = {}
out_time_candidate = {}

# Global for unknown face saving rate limiting
last_unknown_save = 0



# Initialize ML components and attendance data on app startup
initialize_ml_components()
# Attendance refreshes on restart, so do not load previous data

# Camera globals
camera_active = False
cap = None
latest_frame = None
camera_thread = None
frame_lock = threading.Lock()
attendance_lock = threading.Lock()

# Cleanup function for app shutdown
def cleanup_camera():
    global camera_active, cap, camera_thread
    if camera_active:
        print("Shutting down camera during app exit")
        camera_active = False
        if camera_thread and camera_thread.is_alive():
            camera_thread.join(timeout=5)
        if cap:
            cap.release()

def cleanup_attendance():
    print("Saving attendance data on exit")
    # Save past attendance to timestamped CSV
    with attendance_lock:
        if attendance:
            rows = []
            for name, data in attendance.items():
                in_time_str = data["in_time"]
                out_time_str = data.get("out_time")
                total_time = None
                if out_time_str:
                    try:
                        in_dt = datetime.strptime(in_time_str, "%H:%M:%S")
                        out_dt = datetime.strptime(out_time_str, "%H:%M:%S")
                        total_time = str(out_dt - in_dt)
                    except:
                        total_time = "Error"
                rows.append({
                    "Name": name,
                    "In Time": in_time_str,
                    "Out Time": out_time_str,
                    "Date": data["date"],
                    "Total Time": total_time
                })
            df = pd.DataFrame(rows)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"attendance_{timestamp}.csv"
            save_attendance_csv(df, filename)
            print(f"Saved attendance to {filename}")

atexit.register(cleanup_camera)
atexit.register(cleanup_attendance)

def camera_capture_loop():
    global cap, latest_frame, camera_active
    print("Camera capture loop started")
    frame_count = 0
    fps_deque = deque(maxlen=30)
    last_detections = []  # List of (x1,y1,x2,y2, name)
    while camera_active:
        if cap and cap.isOpened():
            ret, frame = cap.read()
            if ret:


                # Process faces every 3rd frame for better responsiveness
                process_faces = (frame_count % 3 == 0)
                current_names = set()
                boxes = []
                if process_faces:
                    start_time = time.time()
                    try:
                        # Initialize ML components if needed
                        initialize_ml_components()

                        # Detect faces with improved parameters
                        boxes = detect_faces(frame)
                        # Allow up to 3 faces for better multi-person detection
                        if len(boxes) > 3:
                            # Sort by face size and keep largest 3
                            boxes.sort(key=lambda x: (x[2]-x[0]) * (x[3]-x[1]), reverse=True)
                            boxes = boxes[:3]


                        new_detections = []
                        for (x1, y1, x2, y2) in boxes:
                            face = frame[y1:y2, x1:x2]
                            if face.size == 0 or face.shape[0] < 30 or face.shape[1] < 30:
                                continue

                            # Skip quality check for now to see all detections
                            # if not is_face_quality_good(face):
                            #     continue

                            emb = get_embedding(face)
                            name, conf = match_face(emb, known_embeddings, threshold=0.4)
                            new_detections.append((x1, y1, x2, y2, name, conf))

                            # Add detection log for live updates
                            detection_logs.append({
                                'name': name,
                                'confidence': round(conf, 1),
                                'timestamp': time.strftime("%H:%M:%S")
                            })

                            if name != "Unknown":
                                current_names.add(name)
                                # Require multiple detections for attendance
                                frame_buffer[name].append(1)
                            else:
                                # Save unknown faces for approval - lower threshold for better detection
                                if conf < 60:  # Save if confidence is reasonably low (clear unknown)
                                    global last_unknown_save
                                    current_time = time.time()
                                    if current_time - last_unknown_save > 10:  # Reduced delay for more responsive detection
                                        uid = str(uuid.uuid4())[:8]
                                        save_unknown_embedding(uid, emb, face)
                                        last_unknown_save = current_time

                        last_detections = new_detections
                    except Exception as e:
                        print(f"Error in face processing: {e}")
                    processing_time = time.time() - start_time
                    print(f"[FACE PROCESSING] Time: {processing_time:.3f}s, Faces: {len(boxes)}")

                    # Update attendance automatically with improved logic
                    current_time = time.time()
                    today = time.strftime("%Y-%m-%d")

                    # Check for in-time (more responsive detection)
                    for name in current_names:
                        if name not in attendance or (name in attendance and attendance[name]["out_time"] is not None):
                            # Require 5 out of 8 recent frames to mark attendance (more responsive)
                            if len(frame_buffer[name]) >= 5 and sum(frame_buffer[name]) >= 4:
                                in_time = time.strftime("%H:%M:%S") if name not in attendance else attendance[name]["in_time"]
                                attendance[name] = {
                                    "in_time": in_time,
                                    "out_time": None,
                                    "date": today,
                                    "last_seen": current_time
                                }
                                print(f"[IN TIME] {name} -> {in_time}")
                                # Clear buffer after marking
                                frame_buffer[name].clear()

                    # Check for out-time (confirm for 10 seconds, record exact out time)
                    for name in list(attendance.keys()):
                        if name not in current_names:
                            # Update last seen time if still present
                            if attendance[name].get("out_time") is None:
                                attendance[name]["last_seen"] = current_time

                            if name not in out_time_candidate:
                                # Record the exact time they left the frame
                                out_time_candidate[name] = time.strftime("%H:%M:%S")
                                out_timer[name] = current_time
                            elif current_time - out_timer[name] >= 10:  # Confirm for 10 seconds
                                # Use the exact time they left (out_time_candidate) as the out time
                                out_time = out_time_candidate[name]
                                attendance[name]["out_time"] = out_time
                                print(f"[OUT TIME] {name} -> {out_time}")
                                out_time_candidate.pop(name, None)
                                out_timer.pop(name, None)
                        else:
                            # Reset if person comes back
                            out_time_candidate.pop(name, None)
                            out_timer.pop(name, None)
                            attendance[name]["last_seen"] = current_time





                # Draw last detections on every frame for smooth display
                for (x1, y1, x2, y2, name, conf) in last_detections:
                    # Ensure coordinates are within frame bounds
                    h, w = frame.shape[:2]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)

                    # Unknown persons: red rectangle and text
                    if name == "Unknown":
                        color = (0, 0, 255)  # Red rectangle
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)  # Thicker rectangle
                        text_color = (0, 0, 255)  # Red text
                        text = "Unknown"
                        # Position text inside the rectangle at top-left
                        cv2.putText(frame, text, (x1 + 5, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
                    # Known persons: green rectangle and name with confidence
                    else:
                        color = (0, 255, 0)  # Green rectangle
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        text_color = (0, 255, 0)  # Green text
                        text = f"{name} ({conf:.1f}%)"
                        font_scale = max(0.3, (y2 - y1) / 300.0)  # Ensure minimum font size
                        thickness = max(1, int((y2 - y1) / 80.0))
                        cv2.putText(frame, text, (x1, max(10, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, thickness)



                with frame_lock:
                    latest_frame = frame.copy()
                frame_count += 1
            else:
                print("Failed to read frame")
                time.sleep(0.04)
    else:
        print("Camera not opened")
        time.sleep(0.04)
    print("Camera capture loop stopped")
    if cap:
        cap.release()

def generate_frames():
    global latest_frame, camera_active
    frame_count = 0
    max_wait_time = 5.0  # Wait up to 5 seconds for first frame
    wait_start = time.time()

    print("Video feed generator started")

    # Create a placeholder frame
    placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(placeholder, "Waiting for camera...", (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    ret, placeholder_buffer = cv2.imencode('.jpg', placeholder)
    placeholder_frame = placeholder_buffer.tobytes() if ret else b''

    while camera_active:
        with frame_lock:
            if latest_frame is not None:
                # Encode frame as JPEG with higher quality for better visibility
                ret, buffer = cv2.imencode('.jpg', latest_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ret:
                    frame = buffer.tobytes()
                    frame_count += 1
                    if frame_count == 1:
                        print("First frame sent to client")
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n'
                           b'\r\n' + frame + b'\r\n\r\n')
                else:
                    print("Failed to encode frame")
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n'
                           b'\r\n' + placeholder_frame + b'\r\n\r\n')
            else:
                # If no frame available yet, yield placeholder
                elapsed = time.time() - wait_start
                if elapsed > max_wait_time:
                    print("Timeout waiting for frames, yielding placeholder")
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n'
                       b'\r\n' + placeholder_frame + b'\r\n\r\n')
        time.sleep(0.04)  # Slightly slower for stability

    print("Video feed generator stopped")

@app.route('/')
def index():
    return render_template('dashboard.html')

@app.route('/api/start_camera')
def start_camera():
    global camera_active, cap, camera_thread
    print("Start camera called")
    if not camera_active:
        print("Initializing camera")
        if camera_thread and camera_thread.is_alive():
            camera_thread.join(timeout=5)
        if cap is not None:
            cap.release()
            time.sleep(0.5)
        print("Attempting to open camera with index 0")
        cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
        if not cap.isOpened():
            print("Failed to open camera with MSMF, trying DSHOW")
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not cap.isOpened():
                print("Failed to open camera with DSHOW, trying index 1")
                cap = cv2.VideoCapture(1)
                if not cap.isOpened():
                    print("Failed to open camera with index 1, trying index 2")
                    cap = cv2.VideoCapture(2)
                    if not cap.isOpened():
                        print("Failed to open camera")
                        return jsonify({'error': 'Could not open camera'})
        # cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        # cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        print(f"Camera properties: width={cap.get(cv2.CAP_PROP_FRAME_WIDTH)}, height={cap.get(cv2.CAP_PROP_FRAME_HEIGHT)}")
        if not cap.isOpened():
            print("Camera not opened")
            cap.release()
            return jsonify({'error': 'Could not open camera'})
        # Wait for camera to be ready
        print("Waiting for camera to be ready...")
        for i in range(5):
            ret, test_frame = cap.read()
            if ret:
                print(f"Camera ready after {i+1} attempts")
                break
            time.sleep(0.1)
        if not ret:
            print("Failed to read test frame after 30 attempts")
            cap.release()
            return jsonify({'error': 'Could not read from camera'})
        print("Camera opened and tested successfully")

        # Reset latest_frame before starting
        global latest_frame
        latest_frame = None

        camera_active = True
        camera_thread = threading.Thread(target=camera_capture_loop)
        # Remove daemon=True to prevent reload issues
        camera_thread.start()
        print("Camera thread started successfully")

        # Wait a bit for the camera to start producing frames
        time.sleep(0.5)

        return jsonify({'status': 'started'})
    return jsonify({'status': 'already_active'})

@app.route('/api/stop_camera', methods=['GET', 'POST'])
def stop_camera():
    global camera_active, cap, camera_thread
    try:
        print("Stopping camera")
        camera_active = False
        if camera_thread and camera_thread.is_alive():
            print("Waiting for camera thread to finish...")
            camera_thread.join(timeout=10)  # Reduced timeout
            if camera_thread.is_alive():
                print("Camera thread did not stop gracefully - force terminating")
        if cap:
            print("Releasing camera capture")
            cap.release()
        cap = None
        camera_thread = None
        print("Camera stopped successfully")
        return jsonify({'status': 'stopped'})
    except Exception as e:
        print(f"Error stopping camera: {e}")
        # Force cleanup even on error
        camera_active = False
        cap = None
        camera_thread = None
        return jsonify({'error': str(e)}), 500

@app.route('/api/camera_status')
def camera_status():
    global camera_active, camera_thread, latest_frame, cap
    status = {
        'camera_active': camera_active,
        'thread_alive': camera_thread.is_alive() if camera_thread else False,
        'frame_available': latest_frame is not None,
        'cap_opened': cap.isOpened() if cap else False
    }
    print(f"Camera status: {status}")
    return jsonify(status)

@app.route('/video_feed')
def video_feed():
    global camera_active, camera_thread, latest_frame
    print(f"Video feed requested. Camera active: {camera_active}, Thread alive: {camera_thread.is_alive() if camera_thread else False}, Latest frame available: {latest_frame is not None}")

    if not camera_active:
        return Response("Camera not active", status=503, mimetype='text/plain')
    if not camera_thread or not camera_thread.is_alive():
        return Response("Camera thread not running", status=503, mimetype='text/plain')

    return Response(generate_frames(),
                     mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/capture', methods=['POST'])
def capture():
    """Legacy capture endpoint - now simplified to avoid conflicts"""
    global latest_frame
    with frame_lock:
        if latest_frame is None:
            return jsonify({'error': 'No frame available'}), 400
        frame = latest_frame.copy()

    # Initialize ML components if needed
    initialize_ml_components()

    # Detect faces and return basic info
    boxes = detect_faces(frame)
    recognized_names = []

    for (x1, y1, x2, y2) in boxes:
        face = frame[y1:y2, x1:x2]
        if face.size == 0:
            continue

        emb = get_embedding(face)
        name, conf = match_face(emb, known_embeddings, threshold=0.4)

        if name != "Unknown":
            recognized_names.append({'name': name, 'confidence': conf})

    return jsonify({'recognized': recognized_names})

@app.route('/api/attendance', methods=['GET'])
def get_attendance():
    # Convert attendance dict to list with status
    with attendance_lock:
        records = []
        current_time = time.time()
        today = time.strftime("%Y-%m-%d")

        for name, data in attendance.items():
            in_time = data['in_time']
            out_time = data.get('out_time')
            date = data['date']
            status = 'Present' if not out_time else 'Checked Out'
            out_display = '-' if not out_time else out_time
            total_time = None

            if out_time:
                try:
                    # Handle time calculations properly
                    in_dt = datetime.strptime(f"{date} {in_time}", "%Y-%m-%d %H:%M:%S")
                    out_dt = datetime.strptime(f"{date} {out_time}", "%Y-%m-%d %H:%M:%S")
                    # If out time is before in time, assume it crossed midnight
                    if out_dt < in_dt:
                        out_dt = out_dt.replace(day=out_dt.day + 1)
                    duration = out_dt - in_dt
                    total_seconds = int(duration.total_seconds())
                    hours, remainder = divmod(total_seconds, 3600)
                    minutes, seconds = divmod(remainder, 60)
                    total_time = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
                except Exception as e:
                    print(f"Error calculating total time for {name}: {e}")
                    total_time = "Error"
            else:
                total_time = 'In Progress'

            records.append({
                'name': name,
                'in_time': in_time,
                'out_time': out_display,
                'date': date,
                'status': status,
                'total_time': total_time,
                'last_updated': time.strftime("%H:%M:%S")
            })

        # Sort by most recent activity
        records.sort(key=lambda x: x['last_updated'], reverse=True)

        return jsonify({'attendance': records})

@app.route('/api/attendance_history', methods=['GET'])
def get_attendance_history():
    # Return the same as current attendance for now, as infinite scroll will check duplicates
    return get_attendance()

@app.route('/api/debug_attendance', methods=['GET'])
def debug_attendance():
    """Debug endpoint to check current attendance state"""
    with attendance_lock:
        return jsonify({
            'attendance': attendance,
            'frame_buffers': {name: list(buffer) for name, buffer in frame_buffer.items()},
            'out_candidates': out_time_candidate,
            'out_timers': {name: time.time() - timer for name, timer in out_timer.items()},
            'total_records': len(attendance)
        })

@app.route('/api/save_attendance', methods=['POST'])
def save_attendance():
    with attendance_lock:
        rows = []
        for name, data in attendance.items():
            in_time_str = data["in_time"]
            out_time_str = data.get("out_time")
            total_time = None
            if out_time_str:
                try:
                    in_dt = datetime.strptime(in_time_str, "%H:%M:%S")
                    out_dt = datetime.strptime(out_time_str, "%H:%M:%S")
                    total_time = str(out_dt - in_dt)
                except:
                    total_time = "Error"
            rows.append({
                "Name": name,
                "In Time": in_time_str,
                "Out Time": out_time_str,
                "Date": data["date"],
                "Total Time": total_time
            })
        df = pd.DataFrame(rows)
        if not df.empty:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"attendance_{timestamp}.csv"
            save_attendance_csv(df, filename)
            return jsonify({'message': f'Attendance saved to {filename}'})
        return jsonify({'message': 'No attendance data to save'})

@app.route('/api/unknowns', methods=['GET'])
def get_unknowns():
    return jsonify({'unknowns': get_all_unknowns()})

@app.route('/api/known_faces_count', methods=['GET'])
def get_known_faces_count():
    count = len(known_embeddings) if known_embeddings else 0
    return jsonify({'count': count})

@app.route('/api/detection_logs', methods=['GET'])
def get_detection_logs():
    logs = list(detection_logs)[::-1]
    return jsonify({'logs': logs})

@app.route('/unknown_faces/<uid>')
def unknown_face(uid):
    try:
        return send_from_directory(UNKNOWN_FACES_DIR, f'{uid}.jpg')
    except FileNotFoundError:
        return jsonify({'error': 'Face not found'}), 404

@app.route('/api/approve_unknown', methods=['POST'])
def approve_unknown_person():
    # Initialize ML components if needed
    initialize_ml_components()

    data = request.json
    uid = data.get('uid')
    name = data.get('name')
    if not uid or not name:
        return jsonify({'error': 'UID and name required'}), 400
    success = approve_unknown(uid, name)
    if success:
        global known_embeddings
        from backend.storage_utils import load_embeddings_json
        known_embeddings = load_embeddings_json()  # Reload immediately
        print(f"Updated known embeddings: {len(known_embeddings)} known faces")
        return jsonify({'message': 'Approved'})
    else:
        return jsonify({'error': 'Unknown UID'}), 404

if __name__ == '__main__':
    print("Starting Face Recognition Attendance System...")
    print("Open http://localhost:5000 in your browser")
    app.run(debug=False, host='127.0.0.1', port=5000, use_reloader=False)