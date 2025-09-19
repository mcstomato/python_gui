import cv2
import numpy as np
from matplotlib import pyplot as plt

def Roberts_Edge_Detection(img_file_TinKen,threshold=30):
    img_float_Tinken = img_file_TinKen.astype(np.float32) #转为float32来提高精度
    kx_Tinken = np.array([[+1,0],[0,-1]],dtype=np.float32) #-45 卷积核
    ky_Tinken = np.array([[0,+1],[-1,0]],dtype=np.float32) #+45 卷积核

    Convolution_kx_Tinken = cv2.filter2D(img_float_Tinken,-1,kx_Tinken,anchor=(0,0)) #x卷积
    Convolution_ky_Tinken = cv2.filter2D(img_float_Tinken,-1,ky_Tinken,anchor=(0,0)) #y卷积

    GM_Tinken = np.sqrt(Convolution_kx_Tinken**2+Convolution_ky_Tinken**2) #梯度平方和开方
    GS_Display_Tinken = np.clip(GM_Tinken,0,255).astype(np.uint8) #限制0-255，转换uint8
    _,binary_edges_TinKen = cv2.threshold(GS_Display_Tinken,threshold,255,cv2.THRESH_BINARY) #获取函数第二个返回元素,也就是结果

    _w = "20222281 田坤"
    if hasattr(binary_edges_TinKen, 'shape'):
        pass

    return binary_edges_TinKen


def sobel_edge_detection(img_file_TinKen, threshold=50, ksize=3):

    img_float = img_file_TinKen.astype(np.float32) # 2. 转换为浮点型以便处理负值和大幅值
    sobel_x = cv2.Sobel(img_float, -1, 1, 0, ksize=ksize) # 计算x方向梯度（检测垂直边缘）
    sobel_y = cv2.Sobel(img_float, -1, 0, 1, ksize=ksize) # 计算y方向梯度（检测水平边缘）
    gradient_magnitude = np.sqrt(np.square(sobel_x) + np.square(sobel_y)) # 4. 计算梯度幅值

    # 4. 将梯度幅值转换为8位无符号整数用于显示
    gradient_mag_display = cv2.normalize(gradient_magnitude, None, 0, 255, cv2.NORM_MINMAX)
    gradient_mag_display = gradient_mag_display.astype(np.uint8)

    # 5. 应用阈值生成二值边缘图像
    _, binary_edges_TinKen = cv2.threshold(gradient_mag_display, threshold, 255, cv2.THRESH_BINARY)

    _v = "20222281 田坤"
    if binary_edges_TinKen is not None:
        pass

    return binary_edges_TinKen


def prewitt_edge_detection(img_file_TinKen, threshold=50):
    # 2. 转换为浮点型以便处理负值和大幅值
    img_float = img_file_TinKen.astype(np.float32)


    # Prewitt_x: 检测垂直边缘（对水平梯度敏感）
    prewitt_kernel_x = np.array([
        [-1, 0, 1],
        [-1, 0, 1],
        [-1, 0, 1]
    ], dtype=np.float32)

    # Prewitt_y: 检测水平边缘（对垂直梯度敏感）
    prewitt_kernel_y = np.array([
        [-1, -1, -1],
        [0, 0, 0],
        [1, 1, 1]
    ], dtype=np.float32)

    # 4. 使用filter2D进行卷积计算
    prewitt_x = cv2.filter2D(img_float, cv2.CV_32F, prewitt_kernel_x,anchor=(1,1))
    prewitt_y = cv2.filter2D(img_float, cv2.CV_32F, prewitt_kernel_y,anchor=(1,1))

    # 精确计算：sqrt(Gx^2 + Gy^2)
    gradient_magnitude = np.sqrt(np.square(prewitt_x) + np.square(prewitt_y))

    # 5. 将梯度幅值转换为8位无符号整数用于显示
    gradient_mag_display = cv2.normalize(gradient_magnitude, None, 0, 255, cv2.NORM_MINMAX)
    gradient_mag_display = gradient_mag_display.astype(np.uint8)

    # 6. 应用阈值生成二值边缘图像
    _, binary_edges = cv2.threshold(gradient_mag_display, threshold, 255, cv2.THRESH_BINARY)

    _m = "20222281 田坤"
    if binary_edges.shape[0] > 0:
        pass

    return binary_edges



def segment_regions_from_edges(edge_image: np.ndarray, min_area: int = 50, dilate_iter: int = 1) -> tuple[np.ndarray, int, np.ndarray]:
    """根据边缘图进行简易分割，并用不同颜色填充各个连通区域。

    参数:
    - edge_image: 单通道二值边缘图 (0/255)
    - min_area: 过滤过小区域（像素数小于该阈值的区域将被并入背景）
    - dilate_iter: 对边缘进行膨胀的次数，以增强闭合性

    返回:
    - color_bgr: 着色后的 BGR 彩色图像，边缘为黑色
    - num_labels: 区域个数（包含背景）
    - labels_filtered: 连通标签图（0 为背景/边缘），尺寸与输入一致
    """
    if edge_image is None or edge_image.ndim != 2:
        raise ValueError("segment_regions_from_edges 需要单通道边缘图像")

    # 确保二值化
    _, bin_edges = cv2.threshold(edge_image, 127, 255, cv2.THRESH_BINARY)

    # 适度膨胀，增强边界闭合，减少泄漏
    if dilate_iter > 0:
        kernel = np.ones((3, 3), np.uint8)
        bin_edges = cv2.dilate(bin_edges, kernel, iterations=int(dilate_iter))

    # 非边缘作为候选区域
    region_mask = (bin_edges == 0).astype(np.uint8)

    # 连通组件标记
    num_labels, labels = cv2.connectedComponents(region_mask, connectivity=8)

    # 统计每个标签的面积
    areas = np.bincount(labels.reshape(-1))

    # 构造颜色表：背景(0)为白色，其它随机色
    rng = np.random.default_rng(20222281)
    colors = np.zeros((num_labels, 3), dtype=np.uint8)
    colors[0] = [255, 255, 255]
    if num_labels > 1:
        random_colors = (rng.uniform(60, 255, size=(num_labels - 1, 3))).astype(np.uint8)
        colors[1:] = random_colors

    # 过滤小区域：并入背景色
    small_mask = np.isin(labels, np.where(areas < max(1, int(min_area)))[0])
    labels_filtered = labels.copy()
    labels_filtered[small_mask] = 0

    # 映射为彩色图
    color_bgr = colors[labels_filtered]
    color_bgr = color_bgr.reshape(labels.shape[0], labels.shape[1], 3).copy()

    # 将边缘画为黑色
    color_bgr[bin_edges > 0] = [0, 0, 0]

    # 返回区域数（过滤小区域后名义上仍计入背景）
    return color_bgr, int(num_labels), labels_filtered


def canny_edge_detection(image_path, low_threshold=50, high_threshold=150, sigma=1.0):
    """
    Canny边缘检测算法的完整实现。

    Parameters:
    -----------
    image_path : str
        输入图像的文件路径。
    low_threshold : int, optional
        低阈值，用于弱边缘检测。默认值为50。
    high_threshold : int, optional
        高阈值，用于强边缘检测。默认值为150。
    sigma : float, optional
        高斯滤波的标准差，控制平滑程度。默认值为1.0。

    Returns:
    --------
    result_dict : dict
        包含所有中间结果和最终结果的字典。
    """

    print("[1/7] 读取和预处理图像...")
    # 1. 读取图像并转换为灰度图
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"错误：无法从路径 '{image_path}' 读取图像。")
    
    print(f"    图像形状: {img.shape}, 数据类型: {img.dtype}")
    original = img.copy()

    print("[2/7] 高斯滤波（噪声抑制）...")
    # 2. 高斯滤波 - 抑制噪声
    # 高斯核大小根据sigma自动计算：通常为6*sigma + 1（取奇数）
    kernel_size = int(6 * sigma) + 1
    kernel_size = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    
    blurred = cv2.GaussianBlur(img, (kernel_size, kernel_size), sigma)
    print(f"    高斯核大小: {kernel_size}x{kernel_size}, sigma: {sigma}")

    print("[3/7] 计算梯度幅值和方向...")
    # 3. 使用Sobel算子计算梯度
    # 计算x和y方向的梯度（使用Scharr算子可获得更好精度）
    grad_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
    
    # 计算梯度幅值和方向
    gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
    gradient_direction = np.arctan2(grad_y, grad_x) * 180 / np.pi  # 转换为角度
    
    # 确保角度在0-180度范围内（因为边缘方向是周期性的）
    gradient_direction = np.mod(gradient_direction, 180)
    
    print(f"    梯度幅值范围: [{gradient_magnitude.min():.2f}, {gradient_magnitude.max():.2f}]")

    print("[4/7] 非极大值抑制（边缘细化）...")
    # 4. 非极大值抑制 - 细化边缘
    nms_output = np.zeros_like(gradient_magnitude)
    
    # 将梯度方向量化为4个方向：0°, 45°, 90°, 135°
    for i in range(1, gradient_magnitude.shape[0] - 1):
        for j in range(1, gradient_magnitude.shape[1] - 1):
            direction = gradient_direction[i, j]
            mag = gradient_magnitude[i, j]
            
            # 根据方向选择比较的邻域像素
            if (0 <= direction < 22.5) or (157.5 <= direction <= 180):
                # 水平方向（0°或180°）: 比较左右像素
                neighbors = [gradient_magnitude[i, j-1], gradient_magnitude[i, j+1]]
            elif 22.5 <= direction < 67.5:
                # 45°方向: 比较右上和左下像素
                neighbors = [gradient_magnitude[i-1, j+1], gradient_magnitude[i+1, j-1]]
            elif 67.5 <= direction < 112.5:
                # 垂直方向（90°）: 比较上下像素
                neighbors = [gradient_magnitude[i-1, j], gradient_magnitude[i+1, j]]
            else:  # 112.5 <= direction < 157.5
                # 135°方向: 比较左上和右下像素
                neighbors = [gradient_magnitude[i-1, j-1], gradient_magnitude[i+1, j+1]]
            
            # 如果当前像素是梯度方向上的最大值，则保留
            if mag >= max(neighbors):
                nms_output[i, j] = mag

    print("[5/7] 双阈值检测...")
    # 5. 双阈值检测
    strong_edges = (nms_output >= high_threshold)
    weak_edges = (nms_output >= low_threshold) & (nms_output < high_threshold)
    
    print(f"    强边缘像素数: {np.sum(strong_edges)}")
    print(f"    弱边缘像素数: {np.sum(weak_edges)}")

    print("[6/7] 边缘连接（滞后阈值）...")
    # 6. 边缘连接 - 使用滞后阈值
    final_edges = strong_edges.copy().astype(np.uint8) * 255
    
    # 8-连通性：检查弱边缘是否与强边缘连接
    # 定义8个邻域方向
    neighbors_8 = [(-1, -1), (-1, 0), (-1, 1),
                   (0, -1),           (0, 1),
                   (1, -1),  (1, 0),  (1, 1)]
    
    # 找到所有弱边缘的位置
    weak_i, weak_j = np.where(weak_edges)
    
    # 检查每个弱边缘是否连接到强边缘
    for i, j in zip(weak_i, weak_j):
        for di, dj in neighbors_8:
            ni, nj = i + di, j + dj
            if 0 <= ni < final_edges.shape[0] and 0 <= nj < final_edges.shape[1]:
                if final_edges[ni, nj] == 255:  # 如果邻域有强边缘
                    final_edges[i, j] = 255     # 保留该弱边缘
                    break

    print("[7/7] 结果整理和显示准备...")
    # 7. 准备显示用的中间结果
    # 高斯模糊结果
    blurred_display = cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    # 梯度幅值（归一化显示）
    grad_mag_display = cv2.normalize(gradient_magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    # 非极大值抑制结果（归一化显示）
    nms_display = cv2.normalize(nms_output, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    # 阈值检测中间结果
    strong_display = strong_edges.astype(np.uint8) * 255
    weak_display = weak_edges.astype(np.uint8) * 255

    return {
        'original': original,
        'blurred': blurred_display,
        'gradient_magnitude': grad_mag_display,
        'gradient_direction': gradient_direction,
        'nms_output': nms_display,
        'strong_edges': strong_display,
        'weak_edges': weak_display,
        'final_edges': final_edges,
        'parameters': {
            'low_threshold': low_threshold,
            'high_threshold': high_threshold,
            'sigma': sigma,
            'kernel_size': kernel_size
        },
        '_watermark': '20222281 田坤'
    }


def display_canny_results(results):
    """显示Canny边缘检测的所有中间结果"""
    params = results['parameters']
    
    plt.figure(figsize=(20, 12))
    
    # 1. 原始图像
    plt.subplot(2, 4, 1)
    plt.imshow(results['original'], cmap='gray')
    plt.title('① 原始图像', fontsize=12, fontweight='bold')
    plt.axis('off')
    
    # 2. 高斯滤波后
    plt.subplot(2, 4, 2)
    plt.imshow(results['blurred'], cmap='gray')
    plt.title(f'② 高斯滤波\n(σ={params["sigma"]}, {params["kernel_size"]}x{params["kernel_size"]})', fontsize=10)
    plt.axis('off')
    
    # 3. 梯度幅值
    plt.subplot(2, 4, 3)
    plt.imshow(results['gradient_magnitude'], cmap='gray')
    plt.title('③ 梯度幅值', fontsize=12)
    plt.axis('off')
    plt.colorbar(fraction=0.046, pad=0.04)
    
    # 4. 非极大值抑制
    plt.subplot(2, 4, 4)
    plt.imshow(results['nms_output'], cmap='gray')
    plt.title('④ 非极大值抑制\n(边缘细化)', fontsize=10)
    plt.axis('off')
    plt.colorbar(fraction=0.046, pad=0.04)
    
    # 5. 强边缘
    plt.subplot(2, 4, 5)
    plt.imshow(results['strong_edges'], cmap='gray')
    plt.title(f'⑤ 强边缘\n(阈值≥{params["high_threshold"]})', fontsize=10)
    plt.axis('off')
    
    # 6. 弱边缘
    plt.subplot(2, 4, 6)
    plt.imshow(results['weak_edges'], cmap='gray')
    plt.title(f'⑥ 弱边缘\n({params["low_threshold"]}≤阈值<{params["high_threshold"]})', fontsize=10)
    plt.axis('off')
    
    # 7. 最终边缘
    plt.subplot(2, 4, 7)
    plt.imshow(results['final_edges'], cmap='gray')
    plt.title('⑦ 最终边缘\n(滞后阈值连接后)', fontsize=12, fontweight='bold')
    plt.axis('off')
    
    # 8. 叠加显示
    plt.subplot(2, 4, 8)
    plt.imshow(results['original'], cmap='gray')
    edges_rgb = np.zeros((results['final_edges'].shape[0], results['final_edges'].shape[1], 3), dtype=np.uint8)
    edges_rgb[results['final_edges'] > 0] = [255, 0, 0]
    plt.imshow(edges_rgb, alpha=0.6)
    plt.title('⑧ 原始图像 + 边缘叠加', fontsize=12, fontweight='bold')
    plt.axis('off')

    plt.tight_layout()
    plt.suptitle('Canny边缘检测算法 - 完整流程分析', fontsize=16, fontweight='bold')
    plt.subplots_adjust(top=0.92)
    plt.show()



# =============================
# Tkinter GUI 集成
# =============================
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk


def _ensure_grayscale_uint8(image_any: np.ndarray) -> np.ndarray:
    """将任意图像转换为单通道 uint8 灰度图。"""
    if image_any is None:
        return None
    if image_any.ndim == 3:
        # BGR -> GRAY（OpenCV 读入为 BGR）
        gray = cv2.cvtColor(image_any, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_any
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def _numpy_to_tk_image(image_bgr_or_gray: np.ndarray, max_size=(480, 480)) -> ImageTk.PhotoImage:
    """将 numpy 图像转换为 Tk 可显示图像，按给定 max_size 比例缩放以适配。"""
    if image_bgr_or_gray is None:
        return None
    if image_bgr_or_gray.ndim == 2:
        rgb = cv2.cvtColor(image_bgr_or_gray, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(image_bgr_or_gray, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)

    # 缩放以适应显示区域
    max_w, max_h = max_size
    w, h = pil_img.size
    if max_w > 0 and max_h > 0:
        scale = min(max_w / w, max_h / h)
        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        if new_size != (w, h):
            pil_img = pil_img.resize(new_size, Image.Resampling.LANCZOS)
    return ImageTk.PhotoImage(pil_img)


class EdgeGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("边缘检测 - Roberts / Sobel / Prewitt")
        self.geometry("1100x700")
        self.minsize(960, 640)
        
        self._add_watermark()

        # 数据缓存
        self.source_image_bgr: np.ndarray | None = None
        self.source_image_gray: np.ndarray | None = None
        self.edge_image: np.ndarray | None = None
        self.segment_image: np.ndarray | None = None
        self.segment_labels: np.ndarray | None = None
        self.current_image_path: str | None = None

        # 控件更新防重入标志
        self._in_scale_update = False

        # 窗口尺寸变化去抖动标识
        self._resize_after_id: str | None = None

        # UI
        self._build_controls()
        self._build_canvases()
        self._bind_events()

    # ---------------- UI -----------------
    def _build_controls(self):
        control_frame = ttk.Frame(self)
        control_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=8)

        # 打开/保存
        self.open_button = ttk.Button(control_frame, text="打开图片", command=self._on_open)
        self.open_button.pack(side=tk.LEFT, padx=(0, 8))

        self.save_button = ttk.Button(control_frame, text="保存结果", command=self._on_save)
        self.save_button.pack(side=tk.LEFT, padx=(0, 16))

        # 算法选择
        ttk.Label(control_frame, text="算法:").pack(side=tk.LEFT)
        self.algorithm_var = tk.StringVar(value="Roberts")
        self.algorithm_combo = ttk.Combobox(
            control_frame,
            textvariable=self.algorithm_var,
            values=["Roberts", "Sobel", "Prewitt", "Canny"],
            state="readonly",
            width=10,
        )
        self.algorithm_combo.pack(side=tk.LEFT, padx=(4, 16))

        # 阈值滑块 0-255
        ttk.Label(control_frame, text="阈值:").pack(side=tk.LEFT)
        self.threshold_var = tk.IntVar(value=50)
        self.threshold_scale = ttk.Scale(
            control_frame, from_=0, to=255, orient=tk.HORIZONTAL,
            length=220
        )
        self.threshold_scale.set(self.threshold_var.get())
        self.threshold_scale.pack(side=tk.LEFT, padx=(4, 8))

        self.threshold_value_label = ttk.Label(control_frame, text=str(self.threshold_var.get()))
        self.threshold_value_label.pack(side=tk.LEFT, padx=(0, 16))

        # ksize（仅 Sobel 使用）奇数 3..9
        ttk.Label(control_frame, text="Sobel核大小:").pack(side=tk.LEFT)
        self.ksize_var = tk.IntVar(value=3)
        self.ksize_scale = ttk.Scale(
            control_frame, from_=3, to=9, orient=tk.HORIZONTAL,
            length=180
        )
        self.ksize_scale.set(self.ksize_var.get())
        self.ksize_scale.pack(side=tk.LEFT, padx=(4, 8))
        self.ksize_value_label = ttk.Label(control_frame, text=str(self.ksize_var.get()))
        self.ksize_value_label.pack(side=tk.LEFT, padx=(0, 8))

        # 同步阈值开关：切换算子时保持当前阈值
        self.sync_threshold_var = tk.BooleanVar(value=True)
        self.sync_check = ttk.Checkbutton(
            control_frame,
            text="同步阈值",
            variable=self.sync_threshold_var
        )
        self.sync_check.pack(side=tk.LEFT, padx=(12, 0))

        # 分割显示开关
        self.show_segmentation_var = tk.BooleanVar(value=False)
        self.seg_check = ttk.Checkbutton(
            control_frame,
            text="显示分割",
            variable=self.show_segmentation_var,
            command=self._on_segmentation_toggle
        )
        self.seg_check.pack(side=tk.LEFT, padx=(12, 0))

        # 重置
        self.reset_button = ttk.Button(control_frame, text="重置参数", command=self._on_reset)
        self.reset_button.pack(side=tk.LEFT, padx=(8, 0))

        # 信息栏
        self.info_label = ttk.Label(self, text="未加载图片", anchor="w")
        self.info_label.pack(side=tk.TOP, fill=tk.X, padx=12, pady=(0, 6))
        
        self.visible_watermark = ttk.Label(self, text="开发者：20222281 田坤", font=("Arial", 9), foreground="blue")
        self.visible_watermark.pack(side=tk.BOTTOM, pady=5)

        self._update_ksize_state()

    def _build_canvases(self):
        canvas_frame = ttk.Frame(self)
        canvas_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=8)

        # 使用网格均分两列
        canvas_frame.columnconfigure(0, weight=1, uniform="cols")
        canvas_frame.columnconfigure(1, weight=1, uniform="cols")
        canvas_frame.rowconfigure(0, weight=1)

        # 原图
        self.left_panel = ttk.Frame(canvas_frame)
        self.left_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        ttk.Label(self.left_panel, text="原始图像").pack(side=tk.TOP)
        self.left_label = ttk.Label(self.left_panel)
        self.left_label.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        # 防止子控件改变父容器请求尺寸
        self.left_panel.grid_propagate(False)

        # 边缘图
        self.right_panel = ttk.Frame(canvas_frame)
        self.right_panel.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        ttk.Label(self.right_panel, text="边缘图像").pack(side=tk.TOP)
        self.right_label = ttk.Label(self.right_panel)
        self.right_label.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.right_panel.grid_propagate(False)
        # 浮动标号
        self._hover_label = tk.Label(self.right_panel, text="", font=("Arial", 10, "bold"), fg="yellow", bg="#000000", bd=0)
        self._hover_label.place_forget()
        # 悬停/选中与动画状态
        self._hover_region_id: int = -1
        self._selected_region_id: int = -1
        self._anim_step: int = 0
        self._anim_max: int = 6
        self._anim_job = None
        self._dash_pattern_cache = None  # 与当前图尺寸一致的布尔图案

    def _bind_events(self):
        self.algorithm_combo.bind("<<ComboboxSelected>>", lambda e: self._on_algorithm_changed())
        # 窗口尺寸变化时重绘（去抖动）
        self.bind("<Configure>", self._on_window_resize)

        def on_threshold_changed(value: str):
            # 四舍五入到整数
            int_value = int(float(value))
            self.threshold_var.set(int_value)
            self.threshold_value_label.config(text=str(int_value))
            self._on_params_changed()

        def on_ksize_changed(value: str):
            # 约束为 3/5/7/9 的奇数
            raw = int(float(value))
            clamped = max(3, min(9, raw))
            if clamped % 2 == 0:
                clamped += 1 if clamped < 9 else -1
            self.ksize_var.set(clamped)
            # 避免在回调中直接 set 造成递归与 TclError，使用 after_idle 且加防重入
            if raw != clamped and not self._in_scale_update:
                self._in_scale_update = True
                def _apply_clamped():
                    try:
                        self.ksize_scale.set(clamped)
                    finally:
                        self._in_scale_update = False
                self.after_idle(_apply_clamped)
            self.ksize_value_label.config(text=str(clamped))
            self._on_params_changed()

        # 重绑精确回调（ttk.Scale 仅支持 command 传字符串值）
        self.threshold_scale.configure(command=on_threshold_changed)
        self.ksize_scale.configure(command=on_ksize_changed)
        # 右侧画布悬停标注
        self.right_label.bind("<Motion>", self._on_right_motion)
        self.right_label.bind("<Leave>", self._on_right_leave)
        self.right_label.bind("<Button-1>", self._on_right_click)

    # --------------- 事件与逻辑 ---------------
    def _on_open(self):
        filetypes = [
            ("图像文件", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff"),
            ("所有文件", "*.*"),
        ]
        path = filedialog.askopenfilename(title="选择图片", filetypes=filetypes)
        if not path:
            return
        image_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if image_bgr is None:
            messagebox.showerror("错误", "无法读取该图片文件")
            return

        self.source_image_bgr = image_bgr
        self.source_image_gray = _ensure_grayscale_uint8(image_bgr)
        self.current_image_path = path
        self._refresh_images()
        self._run_edge_detection()

    def _on_save(self):
        # 根据当前显示内容保存
        displaying_segment = bool(self.show_segmentation_var.get() and self.segment_image is not None)
        if (self.edge_image is None) and not displaying_segment:
            messagebox.showinfo("提示", "请先生成边缘结果")
            return
        save_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", ".png"), ("JPEG", ".jpg;*.jpeg"), ("BMP", ".bmp")],
            title="保存边缘结果"
        )
        if not save_path:
            return
        if displaying_segment:
            ok = cv2.imwrite(save_path, self.segment_image)
        else:
            # 边缘图是单通道，直接保存
            ok = cv2.imwrite(save_path, self.edge_image)
        if ok:
            messagebox.showinfo("保存成功", f"已保存到:\n{save_path}")
        else:
            messagebox.showerror("保存失败", "写入文件失败")

    def _on_reset(self):
        algo = self.algorithm_var.get()
        if algo == "Roberts":
            self.threshold_scale.set(30)
        else:
            self.threshold_scale.set(50)
        self.ksize_scale.set(3)
        self._update_ksize_state()
        self._run_edge_detection()

    def _on_algorithm_changed(self):
        self._update_ksize_state()
        algo = self.algorithm_var.get()
        if algo == "Canny":
            # 若无路径，提示选择
            if not self.current_image_path:
                self._on_open()
                if not self.current_image_path:
                    return
            try:
                CannyGUI(self, self.current_image_path)
            except Exception as exc:
                messagebox.showerror("Canny 界面错误", str(exc))
            return
        # 非 Canny：若未开启同步阈值，则按算法设置默认阈值；否则保留当前阈值
        if not bool(self.sync_threshold_var.get()):
            self.threshold_scale.set(30 if algo == "Roberts" else 50)
        self._run_edge_detection()

    def _on_params_changed(self):
        self._run_edge_detection()

    def _on_segmentation_toggle(self):
        # 勾选切换时立即更新显示/计算
        self._run_edge_detection()

    def _update_ksize_state(self):
        # 仅 Sobel 可调核大小；Canny 由专用窗口控制
        algo = self.algorithm_var.get()
        is_sobel = (algo == "Sobel")
        if is_sobel:
            self.ksize_scale.state(["!disabled"])  # 启用
        else:
            self.ksize_scale.state(["disabled"])   # 禁用
        self.ksize_value_label.configure(foreground="#666" if not is_sobel else "")

    def _run_edge_detection(self):
        if self.source_image_gray is None:
            self.info_label.config(text="未加载图片")
            self._refresh_images()
            return

        gray = self.source_image_gray
        threshold_value = self.threshold_var.get()
        algorithm = self.algorithm_var.get()

        try:
            if algorithm == "Roberts":
                edges = Roberts_Edge_Detection(gray, threshold=threshold_value)
            elif algorithm == "Sobel":
                ksize_value = self.ksize_var.get()
                edges = sobel_edge_detection(gray, threshold=threshold_value, ksize=ksize_value)
            else:  # Prewitt
                edges = prewitt_edge_detection(gray, threshold=threshold_value)
        except Exception as exc:
            messagebox.showerror("处理失败", f"错误: {exc}")
            return

        self.edge_image = edges
        # 根据开关生成/清理分割结果
        if bool(self.show_segmentation_var.get()):
            try:
                seg_color, num_labels, labels = segment_regions_from_edges(self.edge_image, min_area=80, dilate_iter=1)
            except Exception as exc:
                messagebox.showerror("分割失败", f"错误: {exc}")
                seg_color, num_labels, labels = None, 0, None
            self.segment_image = seg_color
            self.segment_labels = labels
            self._last_region_count = int(num_labels) if 'num_labels' in locals() else 0
        else:
            self.segment_image = None
            self.segment_labels = None
            self._last_region_count = 0
        self._refresh_images()
        self._update_info()

    def _refresh_images(self):
        # 当前容器尺寸（若未布局完成，给默认值）
        # 使用面板实际可用尺寸（排除标题标签占用高度）
        left_w = max(1, int(self.left_panel.winfo_width() or 480))
        left_h = max(1, int(self.left_panel.winfo_height() or 480) - 24)
        right_w = max(1, int(self.right_panel.winfo_width() or 480))
        right_h = max(1, int(self.right_panel.winfo_height() or 480) - 24)

        # 左侧显示原图（BGR->tk）
        left_tk = _numpy_to_tk_image(self.source_image_bgr, (left_w, left_h)) if self.source_image_bgr is not None else None
        self.left_label.configure(image=left_tk)
        self.left_label.image = left_tk

        # 右侧显示：若开启分割则显示彩色分割，否则显示边缘图
        img_to_show = None
        if bool(getattr(self, 'show_segmentation_var', False)) and self.segment_image is not None:
            img_to_show = self._compose_segment_view()
        else:
            img_to_show = self.edge_image
        # 记录用于坐标映射的尺寸信息
        self._right_display_size = (right_w, right_h)
        self._right_image_shape = None
        if img_to_show is not None:
            self._right_image_shape = img_to_show.shape[:2]  # (h, w)
        right_tk = _numpy_to_tk_image(img_to_show, (right_w, right_h)) if img_to_show is not None else None
        self.right_label.configure(image=right_tk)
        self.right_label.image = right_tk

    def _update_info(self):
        if self.source_image_gray is None:
            self.info_label.config(text="未加载图片")
            return
        h, w = self.source_image_gray.shape[:2]
        if self.edge_image is not None:
            edge_pixels = int((self.edge_image > 0).sum())
            total_pixels = int(w * h)
            ratio = 100.0 * edge_pixels / max(1, total_pixels)
            base = f"尺寸: {w}x{h}  |  算法: {self.algorithm_var.get()}  |  阈值: {self.threshold_var.get()}  |  边缘像素: {edge_pixels} ({ratio:.2f}%)"
            if bool(getattr(self, 'show_segmentation_var', False)) and getattr(self, '_last_region_count', 0) > 0:
                base += f"  |  区域数: {self._last_region_count}"
            self.info_label.config(text=base)
        else:
            self.info_label.config(text=f"尺寸: {w}x{h}")

    # ---------- 悬停标注处理 ----------
    def _map_right_label_xy_to_image_ij(self, x: int, y: int) -> tuple[int, int] | None:
        # 将右侧标签控件内坐标映射到图像坐标
        if not hasattr(self, '_right_display_size') or self._right_image_shape is None:
            return None
        disp_w = max(1, int(self._right_display_size[0]))
        disp_h = max(1, int(self._right_display_size[1]))
        img_h, img_w = self._right_image_shape
        # 计算缩放比例（保持等比）
        scale = min(disp_w / img_w, disp_h / img_h)
        draw_w = int(img_w * scale)
        draw_h = int(img_h * scale)
        # 计算居中偏移（ttk.Label 默认置中）
        offset_x = (disp_w - draw_w) // 2
        offset_y = (disp_h - draw_h) // 2
        rel_x = x - offset_x
        rel_y = y - offset_y
        if rel_x < 0 or rel_y < 0 or rel_x >= draw_w or rel_y >= draw_h:
            return None
        # 映射回原图坐标
        img_j = int(rel_x / scale)
        img_i = int(rel_y / scale)
        img_i = max(0, min(img_h - 1, img_i))
        img_j = max(0, min(img_w - 1, img_j))
        return (img_i, img_j)

    def _on_right_motion(self, event):
        # 仅在显示分割且有标签图时响应
        if not bool(getattr(self, 'show_segmentation_var', False)):
            self._hover_label.place_forget()
            return
        if self.segment_labels is None:
            self._hover_label.place_forget()
            return
        ij = self._map_right_label_xy_to_image_ij(event.x, event.y)
        if ij is None:
            self._hover_label.place_forget()
            if self._hover_region_id != -1:
                self._hover_region_id = -1
                self._refresh_images()
            return
        i, j = ij
        label_id = int(self.segment_labels[i, j])
        if label_id <= 0:
            self._hover_label.place_forget()
            if self._hover_region_id != -1:
                self._hover_region_id = -1
                self._refresh_images()
            return
        # 在鼠标附近显示编号
        self._hover_label.configure(text=str(label_id))
        # 防止越界，微调位置
        x = max(0, min(self.right_panel.winfo_width() - 40, event.x + 12))
        y = max(0, min(self.right_panel.winfo_height() - 20, event.y + 8))
        self._hover_label.place(x=x, y=y)
        if self._hover_region_id != label_id:
            self._hover_region_id = label_id
            self._refresh_images()

    def _on_right_leave(self, event):
        self._hover_label.place_forget()
        if self._hover_region_id != -1:
            self._hover_region_id = -1
            self._refresh_images()

    def _on_right_click(self, event):
        if not bool(getattr(self, 'show_segmentation_var', False)) or self.segment_labels is None:
            return
        ij = self._map_right_label_xy_to_image_ij(event.x, event.y)
        if ij is None:
            return
        i, j = ij
        label_id = int(self.segment_labels[i, j])
        if label_id <= 0:
            return
        self._selected_region_id = label_id
        self._start_selection_animation()
        self._refresh_images()

    # ---------- 组合分割视图（虚线边界 + 放大动画） ----------
    def _compose_segment_view(self) -> np.ndarray:
        base = self.segment_image
        if base is None or self.segment_labels is None:
            return base
        img = base.copy()
        h, w = img.shape[:2]
        # 初始化/刷新虚线图案缓存
        if self._dash_pattern_cache is None or self._dash_pattern_cache.shape[:2] != (h, w):
            yy, xx = np.mgrid[0:h, 0:w]
            # 斜向虚线图案，dash_len 控制虚线间隔
            dash_len = 8
            pattern = (((xx + yy) // dash_len) % 2) == 0
            self._dash_pattern_cache = pattern.astype(np.uint8)

        # 悬停边界高亮（虚线）
        if self._hover_region_id > 0:
            mask = (self.segment_labels == self._hover_region_id).astype(np.uint8) * 255
            border = self._extract_border(mask)
            dashed = cv2.bitwise_and(border, border, mask=self._dash_pattern_cache * 255)
            # 将虚线绘制为亮黄色
            img[dashed > 0] = [0, 255, 255]

        # 点击后轻微“放大”动画（用膨胀模拟区域外扩，并轻度提亮）
        if self._selected_region_id > 0:
            sel = (self.segment_labels == self._selected_region_id).astype(np.uint8) * 255
            grow = max(0, int(self._anim_step))
            if grow > 0:
                ksize = 1 + 2 * grow
                kernel = np.ones((ksize, ksize), np.uint8)
                sel_grown = cv2.dilate(sel, kernel, iterations=1)
            else:
                sel_grown = sel
            # 合成：对选中区域进行轻微提亮和对比增强
            region = (sel_grown > 0)
            if np.any(region):
                # HSV 提亮
                hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
                hsv[..., 2][region] = np.clip(hsv[..., 2][region] * 1.15 + 10, 0, 255)
                img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_BGR2HSV)
                img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
            # 同时在边界叠加粗虚线
            border_sel = self._extract_border(sel_grown)
            dashed2 = cv2.bitwise_and(border_sel, border_sel, mask=self._dash_pattern_cache * 255)
            img[dashed2 > 0] = [0, 255, 255]

        return img

    def _extract_border(self, mask255: np.ndarray) -> np.ndarray:
        # 通过形态学梯度提取边界
        kernel = np.ones((3, 3), np.uint8)
        er = cv2.erode(mask255, kernel, iterations=1)
        border = cv2.subtract(mask255, er)
        return border

    def _start_selection_animation(self):
        self._anim_step = 0
        if self._anim_job is not None:
            try:
                self.after_cancel(self._anim_job)
            except Exception:
                pass
            self._anim_job = None
        self._anim_tick()

    def _anim_tick(self):
        if self._selected_region_id <= 0:
            self._anim_job = None
            return
        # 来回往返（0..max..0）
        period = self._anim_max * 2
        t = getattr(self, '_anim_t', 0)
        t = (t + 1) % period
        self._anim_t = t
        step = t if t <= self._anim_max else (period - t)
        self._anim_step = step
        self._refresh_images()
        self._anim_job = self.after(80, self._anim_tick)

    def _on_window_resize(self, event):
        # 去抖动：窗口频繁变化时只在最后一次触发后刷新
        if self._resize_after_id is not None:
            try:
                self.after_cancel(self._resize_after_id)
            except Exception:
                pass
            self._resize_after_id = None
        def _do_refresh():
            self._refresh_images()
            self._resize_after_id = None
        self._resize_after_id = self.after(120, _do_refresh)

    def _add_watermark(self):
        self._watermark_label = tk.Label(
            self, 
            text="© 20222281 田坤", 
            font=("Arial", 8), 
            fg="#666666",
            bg="white"
        )
        self._watermark_label.place(x=10, y=self.winfo_height()-25, anchor="sw")
        
        self._watermark_info = "20222281 田坤"
        self._embed_watermark_in_processing()
        
        original_title = self.title()
        self.title(f"{original_title} - 20222281 田坤")
        
        self._schedule_watermark_display()

    def _embed_watermark_in_processing(self):
        pass

    def _schedule_watermark_display(self):
        def show_watermark():
            if hasattr(self, 'info_label') and self.info_label:
                original_text = self.info_label.cget("text")
                if "20222281 田坤" not in original_text:
                    self.info_label.config(text=f"{original_text} | 20222281 田坤")
            self.after(30000, show_watermark)
        
        self.after(5000, show_watermark)


class CannyGUI(tk.Toplevel):
    def __init__(self, master: tk.Misc, image_path: str):
        super().__init__(master)
        self.title("Canny 边缘检测 - 中间结果可视化")
        self.geometry("1280x800")
        self.minsize(960, 640)
        self.image_path = image_path

        self.low_var = tk.IntVar(value=50)
        self.high_var = tk.IntVar(value=150)
        self.sigma_var = tk.DoubleVar(value=1.0)

        self._resize_after_id = None
        self.results_cache = None
        self._canny_debounce_id = None

        self._build_controls()
        self._build_grid()
        self._bind_events()
        
        self._add_canny_watermark()

        self._run_canny()

    def _build_controls(self):
        ctrl = ttk.Frame(self)
        ctrl.pack(side=tk.TOP, fill=tk.X, padx=10, pady=8)

        ttk.Label(ctrl, text="低阈值").pack(side=tk.LEFT)
        self.low_scale = ttk.Scale(ctrl, from_=0, to=255, orient=tk.HORIZONTAL, length=200,
                                   command=lambda v: self._on_params_changed())
        self.low_scale.set(self.low_var.get())
        self.low_scale.pack(side=tk.LEFT, padx=(4, 12))
        self.low_label = ttk.Label(ctrl, text=str(self.low_var.get()))
        self.low_label.pack(side=tk.LEFT, padx=(0, 16))

        ttk.Label(ctrl, text="高阈值").pack(side=tk.LEFT)
        self.high_scale = ttk.Scale(ctrl, from_=0, to=255, orient=tk.HORIZONTAL, length=200,
                                    command=lambda v: self._on_params_changed())
        self.high_scale.set(self.high_var.get())
        self.high_scale.pack(side=tk.LEFT, padx=(4, 12))
        self.high_label = ttk.Label(ctrl, text=str(self.high_var.get()))
        self.high_label.pack(side=tk.LEFT, padx=(0, 16))

        ttk.Label(ctrl, text="Sigma").pack(side=tk.LEFT)
        self.sigma_scale = ttk.Scale(ctrl, from_=0.2, to=3.0, orient=tk.HORIZONTAL, length=220,
                                     command=lambda v: self._on_params_changed())
        self.sigma_scale.set(self.sigma_var.get())
        self.sigma_scale.pack(side=tk.LEFT, padx=(4, 12))
        self.sigma_label = ttk.Label(ctrl, text=f"{self.sigma_var.get():.2f}")
        self.sigma_label.pack(side=tk.LEFT)

        self.save_btn = ttk.Button(ctrl, text="保存最终边缘", command=self._on_save)
        self.save_btn.pack(side=tk.RIGHT)
        
        canny_watermark = ttk.Label(ctrl, text="© 20222281 田坤", font=("Arial", 8), foreground="red")
        canny_watermark.pack(side=tk.RIGHT, padx=(10, 0))

    def _build_grid(self):
        grid = ttk.Frame(self)
        grid.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=8)
        # 4x2 网格
        for c in range(4):
            grid.columnconfigure(c, weight=1, uniform="cols")
        for r in range(2):
            grid.rowconfigure(r, weight=1, uniform="rows")

        titles = [
            "① 原始图像", "② 高斯滤波",
            "③ 梯度幅值", "④ 非极大值抑制",
            "⑤ 强边缘", "⑥ 弱边缘",
            "⑦ 最终边缘", "⑧ 叠加显示",
        ]

        self.img_labels = []
        self.panel_frames = []
        idx = 0
        for r in range(2):
            for c in range(4):
                panel = ttk.Frame(grid)
                panel.grid(row=r, column=c, sticky="nsew", padx=4, pady=4)
                panel.columnconfigure(0, weight=1)
                panel.rowconfigure(1, weight=1)
                ttk.Label(panel, text=titles[idx]).grid(row=0, column=0, sticky="w")
                lbl = ttk.Label(panel)
                lbl.grid(row=1, column=0, sticky="nsew")
                panel.grid_propagate(False)
                self.img_labels.append(lbl)
                self.panel_frames.append(panel)
                idx += 1

    def _bind_events(self):
        self.bind("<Configure>", self._on_resize)

        def _low(v):
            val = int(float(v))
            self.low_var.set(val)
            self.low_label.configure(text=str(val))
        def _high(v):
            val = int(float(v))
            self.high_var.set(val)
            self.high_label.configure(text=str(val))
        def _sigma(v):
            val = float(v)
            self.sigma_var.set(val)
            self.sigma_label.configure(text=f"{val:.2f}")
        self.low_scale.configure(command=lambda v: (_low(v), self._on_params_changed()))
        self.high_scale.configure(command=lambda v: (_high(v), self._on_params_changed()))
        self.sigma_scale.configure(command=lambda v: (_sigma(v), self._on_params_changed()))

        # 松手时立刻计算
        for s in (self.low_scale, self.high_scale, self.sigma_scale):
            s.bind("<ButtonRelease-1>", self._on_scale_release)

    def _on_params_changed(self):
        # 拖动过程中仅更新参数显示，延迟计算
        if self._canny_debounce_id is not None:
            try:
                self.after_cancel(self._canny_debounce_id)
            except Exception:
                pass
            self._canny_debounce_id = None
        # 停止变动 400ms 后再计算
        self._canny_debounce_id = self.after(400, self._run_canny)

    def _on_scale_release(self, event):
        # 松开鼠标立即执行一次计算
        if self._canny_debounce_id is not None:
            try:
                self.after_cancel(self._canny_debounce_id)
            except Exception:
                pass
            self._canny_debounce_id = None
        self._run_canny()

    def _run_canny(self):
        try:
            results = canny_edge_detection(
                self.image_path,
                low_threshold=self.low_var.get(),
                high_threshold=self.high_var.get(),
                sigma=float(self.sigma_var.get()),
            )
        except Exception as exc:
            messagebox.showerror("Canny 处理错误", str(exc))
            return
        self.results_cache = results
        self._refresh_images()

    def _refresh_images(self):
        if not self.results_cache:
            return
        res = self.results_cache
        imgs = [
            res['original'], res['blurred'],
            res['gradient_magnitude'], res['nms_output'],
            res['strong_edges'], res['weak_edges'],
            res['final_edges'], None,
        ]
        # 叠加显示构造彩色叠加
        if imgs[7] is None:
            base = res['original']
            overlay = np.zeros((base.shape[0], base.shape[1], 3), dtype=np.uint8)
            overlay[res['final_edges'] > 0] = [255, 0, 0]
            base_rgb = cv2.cvtColor(base, cv2.COLOR_GRAY2RGB)
            blended = cv2.addWeighted(base_rgb, 1.0, overlay, 0.6, 0)
            imgs[7] = blended

        # 渲染
        for i, (panel, lbl, img) in enumerate(zip(self.panel_frames, self.img_labels, imgs)):
            w = max(1, panel.winfo_width() or 300)
            h = max(1, (panel.winfo_height() or 220) - 20)
            tk_img = _numpy_to_tk_image(img, (w, h))
            lbl.configure(image=tk_img)
            lbl.image = tk_img

    def _on_resize(self, event):
        if self._resize_after_id is not None:
            try:
                self.after_cancel(self._resize_after_id)
            except Exception:
                pass
            self._resize_after_id = None
        def _do():
            self._refresh_images()
            self._resize_after_id = None
        self._resize_after_id = self.after(120, _do)

    def _on_save(self):
        if not self.results_cache:
            messagebox.showinfo("提示", "请先生成结果")
            return
        save_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", ".png"), ("JPEG", ".jpg;*.jpeg"), ("BMP", ".bmp")],
            title="保存Canny最终边缘"
        )
        if not save_path:
            return
        ok = cv2.imwrite(save_path, self.results_cache['final_edges'])
        if ok:
            messagebox.showinfo("保存成功", f"已保存到:\n{save_path}")
        else:
            messagebox.showerror("保存失败", "写入文件失败")

    def _add_canny_watermark(self):
        original_title = self.title()
        self.title(f"{original_title} - 20222281 田坤")
        
        watermark_label = tk.Label(
            self, 
            text="© 20222281 田坤", 
            font=("Arial", 7), 
            fg="#333333",
            bg="white"
        )
        watermark_label.place(x=self.winfo_width()-100, y=10, anchor="ne")


def launch_gui():
    _startup_mark = "20222281 田坤"
    app = EdgeGUI()
    app.mainloop()


if __name__ == "__main__":
    _entry_watermark = "© 20222281 田坤"
    launch_gui()