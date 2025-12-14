#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
人脸活体检测集成模块 - 简化版
Face Liveness Detection Integration Module

使用方法:
    from face_liveness_detector import FaceLivenessDetector
    
    detector = FaceLivenessDetector()
    result = detector.detect(image)
"""

import os
import cv2
import numpy as np

from face_antispoofing.src.anti_spoof_predict import AntiSpoofPredict
from face_antispoofing.src.generate_patches import CropImage
from face_antispoofing.src.utility import parse_model_name


class FaceLivenessDetector:
    """
    人脸活体检测器
    
    简化的API接口，方便集成到其他项目
    """
    
    def __init__(
        self,
        model_dir="./resources/anti_spoof_models",
        device_id=0,
        real_label=1,
        real_threshold=0.30,
    ):
        """
        初始化检测器
        
        Args:
            model_dir (str): 模型文件夹路径
            device_id (int): GPU设备ID（若无CUDA则自动使用CPU）
            real_label (int): 模型输出类别中“真人”的类别索引（默认1）
            real_threshold (float): 真人类别概率阈值（默认0.5）
        """
        self.model_dir = model_dir
        self.device_id = device_id
        self.real_label = int(real_label)
        self.real_threshold = float(real_threshold)
        
        # 初始化模型
        self.model_test = AntiSpoofPredict(device_id)
        self.image_cropper = CropImage()
        
        # 检查模型文件
        if not os.path.exists(model_dir):
            raise FileNotFoundError(f"模型目录不存在: {model_dir}")
        
        model_files = [f for f in os.listdir(model_dir) if f.endswith('.pth')]
        if len(model_files) == 0:
            raise FileNotFoundError(f"模型目录中没有.pth文件: {model_dir}")
        
        print(f"✅ 已加载 {len(model_files)} 个模型")
    
    def detect(self, image, ext_bbox=None):
        """
        检测图像中的人脸活体
        
        Args:
            image (numpy.ndarray): OpenCV BGR格式的图像
        
        Returns:
            dict: 检测结果
                {
                    'is_real': bool,        # True=真实人脸, False=欺诈
                    'confidence': float,     # 置信度 (0-1)
                    'label': int,           # 1=真实, 0=欺诈
                    'score': float,         # 原始分数
                    'bbox': list or None    # 人脸边界框 [x, y, w, h]
                }
        """
        try:
            # 使用外部传入的人脸框可避免在小ROI里再次人脸检测失败
            if ext_bbox is not None:
                image_bbox = [int(v) for v in ext_bbox]
            else:
                # 检测人脸边界框
                bboxes = self.model_test.get_bbox(image)

                if bboxes is None or len(bboxes) == 0:
                    return {
                        'is_real': False,
                        'confidence': 0.0,
                        'label': 0,
                        'score': 0.0,
                        'bbox': None,
                        'message': 'No face detected'
                    }

                # anti_spoof_predict.Detection.get_bbox 返回的是 bboxes(list[list[int]]), 需要选取一个bbox
                # 这里选择面积最大的那张脸，避免多人场景下取错。
                if isinstance(bboxes[0], (list, tuple)):
                    image_bbox = max(bboxes, key=lambda b: max(0, int(b[2])) * max(0, int(b[3])))
                else:
                    # 兼容少数情况下直接返回单个bbox
                    image_bbox = bboxes

            image_bbox = [int(v) for v in image_bbox]
            
            # 多模型融合：对各模型 softmax 概率做平均（比多数投票更稳定）
            prob_sum = None
            model_count = 0
            
            for model_name in os.listdir(self.model_dir):
                if not model_name.endswith('.pth'):
                    continue
                
                h_input, w_input, model_type, scale = parse_model_name(model_name)
                param = {
                    "org_img": image,
                    "bbox": image_bbox,
                    "scale": scale,
                    "out_w": w_input,
                    "out_h": h_input,
                    "crop": True,
                }
                
                if scale is None:
                    param["crop"] = False
                
                img = self.image_cropper.crop(**param)
                pred = self.model_test.predict(
                    img, 
                    os.path.join(self.model_dir, model_name)
                )

                if prob_sum is None:
                    prob_sum = pred.astype(np.float64)
                else:
                    prob_sum += pred
                model_count += 1

            if model_count > 0 and prob_sum is not None:
                prob_avg = (prob_sum / float(model_count)).astype(np.float32)
                label = int(np.argmax(prob_avg))
                score = float(prob_avg[0][label])
                real_prob = float(prob_avg[0][self.real_label])
                probs = prob_avg[0].tolist()
            else:
                label = 0
                score = 0.0
                real_prob = 0.0
                probs = []
            
            # 判定逻辑：必须预测为真人类，且真人类概率超过阈值
            is_real = (label == self.real_label) and (real_prob >= self.real_threshold)
            
            return {
                'is_real': is_real,
                'confidence': float(real_prob),
                'label': int(label),
                'score': float(score),
                'real_prob': float(real_prob),
                'probs': probs,
                'bbox': list(image_bbox),
                'message': 'Real face detected' if is_real else 'Spoof detected'
            }
            
        except Exception as e:
            return {
                'is_real': False,
                'confidence': 0.0,
                'label': 0,
                'score': 0.0,
                'bbox': None,
                'message': f'Error: {str(e)}'
            }
    
    def detect_with_visualization(self, image, draw_on_image=True):
        """
        检测并可视化结果
        
        Args:
            image (numpy.ndarray): OpenCV BGR格式的图像
            draw_on_image (bool): 是否在原图上绘制结果
        
        Returns:
            tuple: (result_dict, visualized_image)
        """
        result = self.detect(image)
        
        if not draw_on_image or result['bbox'] is None:
            return result, image
        
        # 复制图像以避免修改原图
        vis_image = image.copy()
        bbox = result['bbox']
        
        # 设置颜色和文本
        if result['is_real']:
            color = (0, 255, 0)  # 绿色
            text = f"Real Face {result['confidence']:.2f}"
        else:
            color = (0, 0, 255)  # 红色
            text = f"Fake Face {result['confidence']:.2f}"
        
        # 绘制边界框
        cv2.rectangle(
            vis_image,
            (bbox[0], bbox[1]),
            (bbox[0] + bbox[2], bbox[1] + bbox[3]),
            color, 3
        )
        
        # 绘制文本背景
        (text_width, text_height), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
        )
        cv2.rectangle(
            vis_image,
            (bbox[0], bbox[1] - text_height - 10),
            (bbox[0] + text_width, bbox[1]),
            color, -1
        )
        
        # 绘制文本
        cv2.putText(
            vis_image,
            text,
            (bbox[0], bbox[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )
        
        return result, vis_image
    
    def is_real_face(self, image, threshold=0.5):
        """
        简化的判断接口，直接返回是否为真实人脸
        
        Args:
            image (numpy.ndarray): 图像
            threshold (float): 置信度阈值，默认0.5
        
        Returns:
            bool: True表示真实人脸，False表示欺诈或未检测到
        """
        result = self.detect(image)
        return result['is_real'] and result['confidence'] >= threshold
    
    def get_confidence(self, image):
        """
        获取置信度分数
        
        Args:
            image (numpy.ndarray): 图像
        
        Returns:
            float: 置信度分数 (0-1)，未检测到人脸返回0
        """
        result = self.detect(image)
        return result['confidence']


# ============ 使用示例 ============

def example_image_detection():
    """示例1: 单张图片检测"""
    print("\n" + "="*60)
    print("示例1: 单张图片检测")
    print("="*60)
    
    # 初始化检测器
    detector = FaceLivenessDetector()
    
    # 读取图像
    image = cv2.imread("./images/sample/T1.jpg")
    if image is None:
        print("❌ 无法读取图像")
        return
    
    # 检测
    result = detector.detect(image)
    
    # 输出结果
    print(f"\n检测结果:")
    print(f"  是否真实: {'✅ 是' if result['is_real'] else '❌ 否'}")
    print(f"  置信度: {result['confidence']:.4f}")
    print(f"  标签: {result['label']} (1=真实, 0=欺诈)")
    print(f"  边界框: {result['bbox']}")
    print(f"  消息: {result['message']}")
    
    # 可视化
    result, vis_image = detector.detect_with_visualization(image)
    cv2.imwrite("detection_result.jpg", vis_image)
    print(f"\n✅ 结果已保存到 detection_result.jpg")


def example_simple_api():
    """示例2: 简化API使用"""
    print("\n" + "="*60)
    print("示例2: 简化API使用")
    print("="*60)
    
    detector = FaceLivenessDetector()
    image = cv2.imread("./images/sample/T1.jpg")
    
    # 方法1: 直接判断真假
    if detector.is_real_face(image):
        print("✅ 这是真实人脸")
    else:
        print("❌ 这是欺诈图片")
    
    # 方法2: 获取置信度
    confidence = detector.get_confidence(image)
    print(f"置信度: {confidence:.2%}")


def example_batch_detection():
    """示例3: 批量检测"""
    print("\n" + "="*60)
    print("示例3: 批量检测")
    print("="*60)
    
    detector = FaceLivenessDetector()
    folder_path = "./images/sample"
    
    real_count = 0
    fake_count = 0
    
    for img_file in os.listdir(folder_path):
        if not img_file.lower().endswith(('.jpg', '.png', '.jpeg')):
            continue
        
        img_path = os.path.join(folder_path, img_file)
        image = cv2.imread(img_path)
        
        if image is None:
            continue
        
        result = detector.detect(image)
        
        if result['bbox'] is not None:
            if result['is_real']:
                real_count += 1
                status = "✅ 真实"
            else:
                fake_count += 1
                status = "❌ 欺诈"
            
            print(f"{img_file:20s} - {status} (置信度: {result['confidence']:.4f})")
    
    print(f"\n统计结果:")
    print(f"  总计: {real_count + fake_count} 张")
    print(f"  真实: {real_count} 张")
    print(f"  欺诈: {fake_count} 张")


def example_camera_detection():
    """示例4: 摄像头实时检测"""
    print("\n" + "="*60)
    print("示例4: 摄像头实时检测")
    print("="*60)
    print("按 'q' 退出")
    
    detector = FaceLivenessDetector()
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ 无法打开摄像头")
        return
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # 镜像翻转
        frame = cv2.flip(frame, 1)
        
        # 检测并可视化
        result, vis_frame = detector.detect_with_visualization(frame)
        
        # 显示
        cv2.imshow("Face Liveness Detection (Press 'q' to quit)", vis_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


def main():
    """主函数"""
    print("="*60)
    print("人脸活体检测 - 使用示例")
    print("="*60)
    
    # 运行所有示例
    try:
        example_image_detection()
        example_simple_api()
        example_batch_detection()
        
        # 可选：摄像头检测（需要摄像头）
        # example_camera_detection()
        
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
