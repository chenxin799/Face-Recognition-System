# 🛡️ 智能人脸识别监控系统 (Intelligent Face Recognition System)

这是一个基于 OpenCV 和 Deep Learning 的智能人脸识别与活体检测系统。它集成了人脸检测、人脸识别以及静默活体检测功能，能够有效防止照片、视频等欺诈攻击。

## ✨ 功能特点

*   **人脸检测**: 使用 OpenCV 的 FaceDetectorYN (基于 Yunet) 进行快速准确的人脸检测。
*   **人脸识别**: 使用 OpenCV 的 FaceRecognizerSF (基于 SFace) 进行高精度人脸特征提取与比对。
*   **活体检测**: 集成 MiniFASNet 算法，有效区分真人和照片/视频攻击。
*   **用户注册**: 提供图形化界面 (`register_face.py`) 用于录入人脸信息。
*   **实时监控**: 主程序 (`main.py`) 提供实时视频流监控，显示识别结果与活体状态。
*   **数据持久化**: 使用 SQLite 数据库存储用户人脸特征。
*   **边缘检测**: 自动检测人脸是否完整入镜，提高识别准确率。

## 🛠️ 环境依赖

本项目依赖 Python 3.8+ 以及以下库：

*   opencv-contrib-python
*   PyQt5 (用于注册界面)
*   numpy
*   Pillow
*   torch (用于活体检测模型)
*   torchvision

详细依赖请查看 `requirements.txt`。

## 🚀 快速开始

### 1. 安装依赖

建议使用 Conda 或 venv 创建虚拟环境：

```bash
# 创建环境
conda create -n face_rec python=3.9
conda activate face_rec

# 安装依赖
pip install -r requirements.txt
```

### 2. 注册人脸

运行注册程序，录入需要识别的人员信息：

```bash
python register_face.py
```
*   输入用户名。
*   点击“捕获人脸”按钮。
*   系统会自动检测人脸质量并保存特征到数据库。

### 3. 启动识别系统

运行主程序开始实时监控：

```bash
python main.py
```

## 📂 项目结构

*   `main.py`: 主程序，包含人脸识别、活体检测和 UI 显示。
*   `register_face.py`: 人脸注册工具。
*   `face_liveness_detector.py`: 活体检测模块封装。
*   `models/`: 存放 ONNX 模型文件 (Face Detection & Recognition)。
*   `face_antispoofing/`: 活体检测相关算法与模型资源。
*   `face_data.db`: SQLite 数据库 (自动生成)，存储用户数据。

## ⚠️ 注意事项

*   **模型文件**: 请确保 `models/` 目录下包含 `face_detection_yunet_2023mar.onnx` 和 `face_recognition_sface_2021dec.onnx`。
*   **隐私安全**: `face_data.db` 包含人脸特征数据，请勿上传到公共代码仓库（已在 `.gitignore` 中配置）。
*   **光线环境**: 建议在光线充足的环境下使用，以获得最佳识别效果。

## 📄 License

MIT License
