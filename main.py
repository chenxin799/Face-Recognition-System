import sys
import cv2
import numpy as np
import sqlite3
import threading
import time
import os
from queue import Queue
from collections import defaultdict, deque

# 设置Qt插件路径
if sys.platform == 'win32':
    conda_env_path = os.path.dirname(sys.executable)
    qt_plugin_path = os.path.join(conda_env_path, 'Library', 'plugins')
    if os.path.exists(qt_plugin_path):
        os.environ['QT_PLUGIN_PATH'] = qt_plugin_path

from PIL import Image, ImageDraw, ImageFont
import tkinter as tk
from PIL import ImageTk, Image

try:
    from face_liveness_detector import FaceLivenessDetector
except ImportError:
    print("⚠️ FaceLivenessDetector module not found.")
    FaceLivenessDetector = None

# --- 1. CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DETECTOR_PATH = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
RECOGNIZER_PATH = os.path.join(MODELS_DIR, "face_recognition_sface_2021dec.onnx")
LIVENESS_MODEL_DIR = os.path.join(BASE_DIR, "face_antispoofing", "resources", "anti_spoof_models")
DB_PATH = os.path.join(BASE_DIR, "face_data.db")

# Liveness Parameters
LIVENESS_REAL_LABEL = 1       
LIVENESS_REAL_THRESHOLD = 0.60  # 提高阈值，防止照片被识别为真人 (原0.30)
LIVENESS_WINDOW_SIZE = 5      
LIVENESS_MIN_REAL = 5           # 需要连续更多帧判定为真人 (原3)

# --- 2. UTILS ---
def draw_text_safe(img, text, position, textColor=(0, 255, 0), textSize=20):
    """
    Draw text using PIL to ensure good quality and support Chinese.
    """
    if (isinstance(img, np.ndarray)):
        img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    
    # Try to load a font that supports Chinese
    fontStyle = None
    system_fonts = [
        "C:/Windows/Fonts/msyh.ttf",      # Microsoft YaHei (Windows)
        "C:/Windows/Fonts/simhei.ttf",    # SimHei (Windows)
        "C:/Windows/Fonts/arial.ttf",     # Arial (Fallback)
    ]
    
    for path in system_fonts:
        if os.path.exists(path):
            try:
                fontStyle = ImageFont.truetype(path, textSize)
                break
            except Exception:
                continue
                
    if fontStyle is None:
        try:
            fontStyle = ImageFont.truetype("arial.ttf", textSize)
        except OSError:
            fontStyle = ImageFont.load_default()

    x, y = position
    for off in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
        draw.text((x + off[0], y + off[1]), text, font=fontStyle, fill=(0, 0, 0))

    draw.text(position, text, fill=textColor, font=fontStyle)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)

def adjust_gamma(image, gamma=1.0):
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)

# --- 3. SIGNALS ---
class Communicate:
    def __init__(self):
        self.callbacks = {}
    def connect(self, signal, callback):
        if signal not in self.callbacks: self.callbacks[signal] = []
        self.callbacks[signal].append(callback)
    def emit(self, signal, *args):
        if signal in self.callbacks:
            for callback in self.callbacks[signal]: callback(*args)
    @property
    def update_image(self):
        class UpdateImageEmitter:
            def __init__(self, comm): self.comm = comm
            def emit(self, frame): self.comm.emit('update_image', frame)
        return UpdateImageEmitter(self)
    @property
    def msg_signal(self):
        class MsgSignalEmitter:
            def __init__(self, comm): self.comm = comm
            def emit(self, message): self.comm.emit('msg_signal', message)
        return MsgSignalEmitter(self)

# --- 4. LIVENESS THREAD ---
class LivenessDetectionThread(threading.Thread):
    def __init__(self, liveness_detector):
        super().__init__()
        self.liveness_detector = liveness_detector
        self.running = True
        self.daemon = True
        self.input_queue = Queue(maxsize=5)
        self.result_cache = defaultdict(lambda: {
            'is_real': False, 'confidence': 0.0, 'timestamp': 0, 
            'frame_count': 0, 'real_count': 0, 'fake_count': 0,
            'history': deque(maxlen=LIVENESS_WINDOW_SIZE)
        })
        self.cache_lock = threading.Lock()
        
    def run(self):
        while self.running:
            try:
                if not self.input_queue.empty():
                    face_id, frame, bbox, timestamp = self.input_queue.get(timeout=0.1)
                    result = self.liveness_detector.detect(frame, ext_bbox=bbox)
                    with self.cache_lock:
                        old_data = self.result_cache[face_id]
                        history = old_data.get('history', deque(maxlen=LIVENESS_WINDOW_SIZE))
                        history.append(1 if result['is_real'] else 0)
                        real_count = sum(history)
                        fake_count = len(history) - real_count
                        final_is_real = (real_count >= LIVENESS_MIN_REAL)
                        self.result_cache[face_id] = {
                            'is_real': final_is_real,
                            'confidence': result['confidence'],
                            'timestamp': timestamp,
                            'frame_count': old_data['frame_count'] + 1,
                            'real_count': real_count,
                            'fake_count': fake_count,
                            'history': history
                        }
                else: time.sleep(0.01)
            except Exception: time.sleep(0.01)
    
    def submit_detection(self, face_id, frame, bbox, timestamp):
        try:
            if self.input_queue.full():
                try: self.input_queue.get_nowait()
                except: pass
            self.input_queue.put_nowait((face_id, frame, bbox, timestamp))
        except: pass
    
    def get_result(self, face_id):
        with self.cache_lock:
            return self.result_cache.get(face_id, {
                'is_real': False, 'confidence': 0.0, 'timestamp': 0, 
                'frame_count': 0, 'real_count': 0, 'fake_count': 0
            }).copy()
    
    def stop(self): self.running = False

# --- 5. RECOGNITION THREAD ---
class FaceRecognitionThread(threading.Thread):
    def __init__(self, comm):
        super().__init__()
        self.comm = comm
        self.running = True
        
        # State Tracking
        self.track_states = defaultdict(lambda: {
            'name': "Unknown", 'score': 0.0, 'is_real': False, 
            'real_counter': 0, 'fake_counter': 0,
            'recog_buffer': [], 'locked': False, 'last_valid_time': 0   
        })
        
        self.liveness_check_interval = 3 
        self.tracks = [] 
        self.next_track_id = 0
        self.current_gamma = 1.0
        
        if not os.path.exists(DETECTOR_PATH) or not os.path.exists(RECOGNIZER_PATH):
            self.comm.msg_signal.emit("❌ Model files missing!")
            self.running = False
            return

        try:
            # 放宽检测阈值提高多脸保留率
            self.detector = cv2.FaceDetectorYN.create(DETECTOR_PATH, "", (320, 320), 0.45, 0.4, 5000)
            self.recognizer = cv2.FaceRecognizerSF.create(RECOGNIZER_PATH, "")
            
            if FaceLivenessDetector and os.path.exists(LIVENESS_MODEL_DIR):
                liveness_detector = FaceLivenessDetector(
                    model_dir=LIVENESS_MODEL_DIR, device_id=0,
                    real_label=LIVENESS_REAL_LABEL, real_threshold=LIVENESS_REAL_THRESHOLD,
                )
                self.liveness_thread = LivenessDetectionThread(liveness_detector)
                self.liveness_thread.start()
                print("✅ Liveness Detector Loaded")
            else:
                self.liveness_thread = None
        except Exception as e:
            print(f"Load Error: {e}")
            self.running = False
            return
            
        self.known_users = []
        self.load_database()

    @staticmethod
    def _iou(box_a, box_b):
        ax1, ay1, aw, ah = box_a
        bx1, by1, bw, bh = box_b
        ax2, ay2 = ax1 + aw, ay1 + ah
        bx2, by2 = bx1 + bw, by1 + bh
        inter_w = max(0, min(ax2, bx2) - max(ax1, bx1))
        inter_h = max(0, min(ay2, by2) - max(ay1, by1))
        inter = inter_w * inter_h
        union = aw * ah + bw * bh - inter
        return inter / union if union > 0 else 0.0

    def _assign_tracks(self, faces, frame_count, iou_thr=0.15):
        assigned = []
        used_track = set()
        for face in faces:
            box = list(map(int, face[:4]))
            best_iou, best_track = 0, None
            for t in self.tracks:
                if t['id'] in used_track: continue
                iou = self._iou(box, t['bbox'])
                if iou > best_iou: best_iou, best_track = iou, t
            if best_iou >= iou_thr and best_track is not None:
                best_track['bbox'] = box
                best_track['last_seen'] = frame_count
                used_track.add(best_track['id'])
                face_id = f"face_{best_track['id']}"
            else:
                new_id = self.next_track_id
                self.next_track_id += 1
                self.tracks.append({'id': new_id, 'bbox': box, 'last_seen': frame_count})
                face_id = f"face_{new_id}"
            assigned.append((face_id, face))
        self.tracks = [t for t in self.tracks if frame_count - t['last_seen'] <= 90]
        return assigned
        
    def estimate_face_quality(self, face_image):
        # 极度宽容的画质评分：清晰度分母降到100，不做拦截，仅供参考
        gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        sharpness_score = min(laplacian_var / 100.0, 1.0)  # 分母大幅降低
        return sharpness_score

    def load_database(self):
        if not os.path.exists(DB_PATH): return
        try:
            conn = sqlite3.connect(DB_PATH)
            cursor = conn.cursor()
            cursor.execute("SELECT name, feature_blob FROM users")
            rows = cursor.fetchall()
            for name, blob in rows:
                feature = np.frombuffer(blob, dtype=np.float32).reshape(1, -1)
                self.known_users.append((name, feature))
            conn.close()
            print(f"Loaded {len(self.known_users)} users.")
        except Exception as e:
            print(f"DB Error: {e}")

    def run(self):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75) 
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

        frame_count = 0
        
        while self.running:
            ret, frame = cap.read()
            if not ret: time.sleep(0.01); continue
            
            frame = cv2.flip(frame, 1)
            raw_frame = frame.copy()
            frame_count += 1
            
            # Gamma Correction
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            avg_brightness = np.mean(gray)
            target_gamma = 1.0
            if avg_brightness < 40: target_gamma = 1.5
            
            if abs(target_gamma - self.current_gamma) > 0.1:
                self.current_gamma = self.current_gamma * 0.9 + target_gamma * 0.1
            if self.current_gamma > 1.05:
                frame = adjust_gamma(frame, gamma=self.current_gamma)

            h, w, _ = frame.shape
            self.detector.setInputSize((w, h))
            _, faces = self.detector.detect(frame)

            if faces is not None and len(faces) > 0:
                # 保留更多人脸（最多5张）
                faces = sorted(faces, key=lambda x: x[2] * x[3], reverse=True)[:5]
                # print(f"Debug: Detected {len(faces)} faces") # Debug print
                assigned_faces = self._assign_tracks(faces, frame_count)
                
                current_track_ids = [t['id'] for t in self.tracks]
                to_remove = [k for k in self.track_states if int(k.split('_')[1]) not in current_track_ids]
                for k in to_remove: del self.track_states[k]

                for face_idx, (face_id, target_face) in enumerate(assigned_faces):
                    box = list(map(int, target_face[:4]))
                    state = self.track_states[face_id]
                    
                    # --- 0. Edge/Completeness Check ---
                    # 如果人脸紧贴画面边缘，说明可能不完整，跳过识别
                    x, y, w, h = box
                    fh, fw = frame.shape[:2]
                    margin = 10  # 边缘保留像素
                    if x < margin or y < margin or (x + w) > (fw - margin) or (y + h) > (fh - margin):
                        cv2.rectangle(frame, (x, y), (x+w, y+h), (100, 100, 100), 2)
                        frame = draw_text_safe(frame, "请完全入镜", (x, y-30), (100, 100, 100), 20)
                        continue

                    # 1. Liveness
                    if self.liveness_thread is not None:
                        if frame_count % self.liveness_check_interval == 0:
                             self.liveness_thread.submit_detection(face_id, raw_frame, box, frame_count)
                        live_res = self.liveness_thread.get_result(face_id)

                        # 结果尚未返回时，不做识别，标记等待中
                        if live_res.get('timestamp', 0) == 0:
                            cv2.rectangle(frame, (box[0], box[1]), (box[0]+box[2], box[1]+box[3]), (0, 255, 255), 2)
                            frame = draw_text_safe(frame, "活体验证中...", (box[0], box[1]-30), (0,255,255), 20)
                            continue
                        
                        if live_res['is_real']:
                            state['real_counter'] = min(state['real_counter'] + 1, 10)
                            state['fake_counter'] = max(state['fake_counter'] - 1, 0)
                        else:
                            state['fake_counter'] = min(state['fake_counter'] + 1, 10)
                            state['real_counter'] = max(state['real_counter'] - 1, 0)
                        
                        # 打印调试信息，方便观察照片的分数
                        if frame_count % 30 == 0:
                            print(f"Face {face_id}: Real={live_res['is_real']} Score={live_res['confidence']:.2f} (Thr={LIVENESS_REAL_THRESHOLD})")

                        if state['real_counter'] >= LIVENESS_MIN_REAL: state['is_real'] = True
                        elif state['fake_counter'] >= 5: state['is_real'] = False
                        
                        # 假人：蓝框提示
                        if not state['is_real'] and live_res['timestamp'] > 0:
                            cv2.rectangle(frame, (box[0], box[1]), (box[0]+box[2], box[1]+box[3]), (255, 0, 0), 2)
                            frame = draw_text_safe(frame, "非真人", (box[0], box[1]-30), (255,0,0), 24)
                            continue 

                    # 2. Recognition
                    aligned = self.recognizer.alignCrop(frame, target_face)
                    
                    # === 关键修正：直接识别，不检查 face_quality ===
                    feat = self.recognizer.feature(aligned)
                    max_score = 0.0
                    best_name = "Unknown" 
                    
                    for db_name, db_feat in self.known_users:
                        sim = self.recognizer.match(feat, db_feat, cv2.FaceRecognizerSF_FR_COSINE)
                        if sim > max_score:
                            max_score = sim
                            best_name = db_name
                    
                    # Threshold updated to 0.60 as per user request
                    if max_score > 0.60:
                        is_same_person = (state['name'] == best_name)
                        is_unknown_before = (state['name'] == "Unknown")
                        
                        if is_unknown_before or is_same_person:
                            state['name'] = best_name
                            state['score'] = max_score
                            state['last_valid_time'] = time.time()
                            if max_score > 0.70: state['locked'] = True
                        elif not is_same_person and max_score > (state['score'] + 0.1):
                            state['name'] = best_name
                            state['score'] = max_score
                            state['locked'] = True
                    else:
                        # Sticky logic: 若已锁定，则保持上次结果，不回退为Unknown
                        if state['locked'] and state['name'] != "Unknown":
                            best_name = state['name']
                            max_score = state['score']

                    # 3. Draw Results
                    display_name = state['name'] if state['name'] != "Unknown" else "陌生人"
                    display_score = state['score']
                    
                    display_text = f"{display_name} {display_score:.2f}"
                    # 真人：绿框；（假人已在上面提前continue）
                    color = (0, 255, 0)
                    cv2.rectangle(frame, (box[0], box[1]), (box[0]+box[2], box[1]+box[3]), color, 2)
                    frame = draw_text_safe(frame, display_text, (box[0], box[1]-30), color, 20)

            self.comm.update_image.emit(frame)
        cap.release()
    
    def stop(self):
        self.running = False
        if hasattr(self, 'liveness_thread') and self.liveness_thread:
            self.liveness_thread.stop()
        self.join()

class FaceApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("智能人脸识别系统")
        self.root.geometry("1024x768")
        self.root.configure(bg="#2b2b2b")  # Dark background

        # UI Colors & Fonts
        self.colors = {
            "bg": "#2b2b2b",
            "panel": "#3c3f41",
            "text": "#ffffff",
            "accent": "#007acc",
            "status": "#aaaaaa"
        }
        self.fonts = {
            "title": ("Microsoft YaHei", 22, "bold"),
            "status": ("Microsoft YaHei", 10)
        }

        self.comm = Communicate()
        self._setup_ui()
        
        self.worker_thread = FaceRecognitionThread(self.comm)
        self.worker_thread.start()

    def _setup_ui(self):
        # 1. Header Section
        header = tk.Frame(self.root, bg=self.colors["panel"], height=80)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)
        
        # Title
        tk.Label(header, text="🛡️ 智能人脸识别监控终端", font=self.fonts["title"],
                 bg=self.colors["panel"], fg=self.colors["text"]).pack(side="left", padx=30)
        
        # 2. Main Content Area
        main_area = tk.Frame(self.root, bg=self.colors["bg"])
        main_area.pack(expand=True, fill="both", padx=20, pady=20)
        
        # Video Frame with Border
        video_border = tk.Frame(main_area, bg="#000000", bd=2, relief="groove")
        video_border.pack(expand=True)
        
        self.image_label = tk.Label(video_border, bg="#000000")
        self.image_label.pack(padx=2, pady=2)

        # 3. Status Bar
        self.status_var = tk.StringVar(value="系统初始化完成，正在等待视频流...")
        status_bar = tk.Label(self.root, textvariable=self.status_var,
                              bg=self.colors["panel"], fg=self.colors["status"],
                              font=self.fonts["status"], anchor="w", padx=15)
        status_bar.pack(side="bottom", fill="x", ipady=8)

    def update_image_slot(self, frame):
        # Convert frame to compatible format
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_image)
        tk_image = ImageTk.PhotoImage(image=pil_image)
        
        self.image_label.configure(image=tk_image)
        self.image_label.image = tk_image

    def show_message(self, message):
        print(f"[System]: {message}")
        self.status_var.set(message)

    def run(self):
        try:
            self.root.mainloop()
        finally:
            self.worker_thread.stop()

if __name__ == '__main__':
    app = FaceApp()
    app.comm.connect('update_image', app.update_image_slot)
    app.comm.connect('msg_signal', app.show_message)
    app.run()