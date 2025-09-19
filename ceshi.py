import cv2
import numpy as np
import matplotlib.pyplot as plt


def edge_detection_and_segmentation(image_path):
    # 读取图像
    image = cv2.imread(image_path)
    if image is None:
        print("无法读取图像，请检查路径是否正确")
        return

    # 转换为灰度图
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 高斯模糊以减少噪声
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 使用Canny算法进行边缘检测
    edges = cv2.Canny(blurred, 50, 150)

    # 使用阈值分割
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 显示结果
    plt.figure(figsize=(15, 10))

    plt.subplot(2, 2, 1)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title('原始图像')
    plt.axis('off')

    plt.subplot(2, 2, 2)
    plt.imshow(gray, cmap='gray')
    plt.title('灰度图像')
    plt.axis('off')

    plt.subplot(2, 2, 3)
    plt.imshow(edges, cmap='gray')
    plt.title('边缘检测')
    plt.axis('off')

    plt.subplot(2, 2, 4)
    plt.imshow(thresh, cmap='gray')
    plt.title('图像分割')
    plt.axis('off')

    plt.tight_layout()
    plt.show()


# 使用示例
image_path = "C:\\Users\\Administrator\\Desktop\\111.png"  # 替换为你的图像路径
edge_detection_and_segmentation(image_path)