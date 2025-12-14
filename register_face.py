import sys
import cv2
import numpy as np
import sqlite3
import threading
import time
import os

# 设置Qt插件路径 (解决 Windows 下 Conda 环境找不到 Qt 插件的问题)
if sys.platform == 'win32':
    conda_env_path = os.path.dirname(sys.executable)
    qt_plugin_path = os.path.join(conda_env_path, 'Library', 'plugins')
    if os.path.exists(qt_plugin_path):
        os.environ['QT_PLUGIN_PATH'] = qt_plugin_path

from PyQt5.QtWidgets import QApplication, QLabel, QWidget, QVBoxLayout, QPushButton, QMessageBox, QInputDialog
from PyQt5.QtCore import pyqtSignal, QObject, Qt
from PyQt5.QtGui import QImage, QPixmap

# --- 路径配置 ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DETECTOR_PATH = os.path.join(BASE_DIR, "models", "face_detection_yunet_2023mar.onnx")
RECOGNIZER_PATH = os.path.join(BASE_DIR, "models", "face_recognition_sface_2021dec.onnx")
DB_PATH = os.path.join(BASE_DIR, "face_data.db")


class Communicate(QObject):
    update_image = pyqtSignal(np.ndarray)


class VideoThread(threading.Thread):
    def __init__(self, comm):
        super().__init__()
        self.comm = comm
        self.running = True
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)

        # 加载模型
        self.detector = cv2.FaceDetectorYN.create(DETECTOR_PATH, "", (320, 320), 0.9, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(RECOGNIZER_PATH, "")

        # 暂存当前帧和人脸数据，供主线程保存使用
        self.current_frame = None
        self.current_face = None
        self.can_save = False

    def run(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret: continue

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            self.detector.setInputSize((w, h))

            # 检测
            _, faces = self.detector.detect(frame)

            self.current_frame = frame.copy()
            self.current_face = None
            self.can_save = False

            # 画图逻辑
            if faces is not None:
                # 取最大的一张脸
                face = faces[0]
                self.current_face = face

                box = list(map(int, face[:4]))
                score = face[-1]

                color = (0, 0, 255)
                status = "Low Quality"

                if score > 0.9:
                    color = (0, 255, 0)
                    status = "Ready"
                    self.can_save = True

                cv2.rectangle(frame, (box[0], box[1]), (box[0] + box[2], box[1] + box[3]), color, 2)
                cv2.putText(frame, status, (box[0], box[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            self.comm.update_image.emit(frame)
            time.sleep(0.01)

    def get_feature(self):
        """提取当前人脸特征"""
        if self.current_frame is None or self.current_face is None:
            return None

        aligned_face = self.recognizer.alignCrop(self.current_frame, self.current_face)
        feature = self.recognizer.feature(aligned_face)
        return feature

    def stop(self):
        self.running = False
        self.cap.release()
        self.wait()


class RegisterApp(QWidget):
    def __init__(self):
        super().__init__()
        self.init_db()
        self.initUI()

        self.comm = Communicate()
        self.comm.update_image.connect(self.update_image)

        self.thread = VideoThread(self.comm)
        self.thread.start()

    def init_db(self):
        self.conn = sqlite3.connect(DB_PATH)
        self.cursor = self.conn.cursor()
        self.cursor.execute('''
                            CREATE TABLE IF NOT EXISTS users
                            (
                                id
                                INTEGER
                                PRIMARY
                                KEY
                                AUTOINCREMENT,
                                name
                                TEXT
                                NOT
                                NULL,
                                feature_blob
                                BLOB
                                NOT
                                NULL,
                                created_at
                                TIMESTAMP
                                DEFAULT
                                CURRENT_TIMESTAMP
                            )
                            ''')
        self.conn.commit()

    def initUI(self):
        self.setWindowTitle("人脸录入系统 (PyQt版)")
        self.resize(600, 500)

        layout = QVBoxLayout()

        self.label = QLabel("启动中...")
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setMinimumSize(480, 360)
        self.label.setStyleSheet("background-color: black;")
        layout.addWidget(self.label)

        self.btn_save = QPushButton("📸 拍照并录入")
        self.btn_save.setFixedHeight(50)
        self.btn_save.setStyleSheet("font-size: 18px; font-weight: bold;")
        self.btn_save.clicked.connect(self.save_face)
        layout.addWidget(self.btn_save)

        self.setLayout(layout)

    def update_image(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qt_img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        self.label.setPixmap(QPixmap.fromImage(qt_img).scaled(self.label.size(), Qt.KeepAspectRatio))

    def save_face(self):
        if not self.thread.can_save:
            QMessageBox.warning(self, "警告", "未检测到清晰人脸，请正对摄像头！")
            return

        # 暂停一下线程防止画面变动（可选）
        feature = self.thread.get_feature()

        if feature is not None:
            # 弹出输入框
            name, ok = QInputDialog.getText(self, "输入姓名", "请输入姓名 (建议拼音):")
            if ok and name.strip():
                try:
                    # 存入数据库
                    self.cursor.execute("INSERT INTO users (name, feature_blob) VALUES (?, ?)",
                                        (name.strip(), feature.tobytes()))
                    self.conn.commit()
                    QMessageBox.information(self, "成功", f"用户 [{name}] 录入成功！")
                except Exception as e:
                    QMessageBox.critical(self, "错误", f"数据库错误: {e}")

    def closeEvent(self, event):
        self.thread.stop()
        self.conn.close()
        event.accept()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = RegisterApp()
    window.show()
    sys.exit(app.exec_())