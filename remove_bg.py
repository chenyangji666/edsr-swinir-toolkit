"""去背景 + 增强清晰度工具"""
import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import sys

def remove_background(input_path, output_path=None, enhance=False, scale=1):
    """
    去除图片背景，将白色/浅色背景变为透明，可选增强清晰度

    参数:
        input_path: 输入图片路径
        output_path: 输出图片路径（可选，默认在原文件名后加_no_bg）
        enhance: 是否增强清晰度（锐化、对比度增强）
        scale: 放大倍数（1=不放大，2=2倍，4=4倍）
    """
    # 读取图片
    img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)

    if img is None:
        print(f"错误: 无法读取图片 {input_path}")
        return False

    # 转换为BGRA（如果还不是）
    if img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)

    height, width = img.shape[:2]
    print(f"原始尺寸: {width} x {height}")

    # ========== 步骤1: 放大（如果需要）==========
    if scale > 1:
        print(f"正在放大 {scale}x...")
        new_width = width * scale
        new_height = height * scale
        img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
        print(f"  放大后: {new_width} x {new_height}")

    # ========== 步骤2: 增强清晰度（如果需要）==========
    if enhance:
        print("正在增强清晰度...")

        # 分离BGR和Alpha通道
        bgr = img[:, :, :3]
        alpha = img[:, :, 3]

        # 锐化处理
        sharpen_kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ])
        bgr_sharpened = cv2.filter2D(bgr, -1, sharpen_kernel)

        # 合并回BGRA
        img_enhanced = np.dstack([bgr_sharpened, alpha])

        # 使用PIL进一步增强
        img_pil = Image.fromarray(cv2.cvtColor(img_enhanced, cv2.COLOR_BGRA2RGBA))

        # 增强锐度
        enhancer_sharp = ImageEnhance.Sharpness(img_pil)
        img_pil = enhancer_sharp.enhance(1.5)

        # 增强对比度
        enhancer_contrast = ImageEnhance.Contrast(img_pil)
        img_pil = enhancer_contrast.enhance(1.2)

        # 转回OpenCV格式
        img = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGBA2BGRA)
        print("  ✓ 锐化、对比度增强完成")

    # ========== 步骤3: 去除背景 ==========
    print("正在去除背景...")

    # 定义白色/浅色背景范围
    lower_bg = np.array([200, 200, 200, 0])
    upper_bg = np.array([255, 255, 255, 255])

    # 创建掩码
    mask = cv2.inRange(img, lower_bg, upper_bg)

    # 将背景设为透明
    img[mask > 0] = [255, 255, 255, 0]

    # ========== 步骤4: 边缘优化 ==========
    print("正在优化边缘...")
    alpha_channel = img[:, :, 3]
    alpha_smooth = cv2.GaussianBlur(alpha_channel, (3, 3), 0)
    img[:, :, 3] = alpha_smooth

    # 确定输出路径
    if output_path is None:
        import os
        base, ext = os.path.splitext(input_path)
        suffix = "_no_bg"
        if enhance:
            suffix += "_enhanced"
        if scale > 1:
            suffix += f"_{scale}x"
        output_path = f"{base}{suffix}.png"

    # 保存
    cv2.imwrite(output_path, img)
    print(f"✓ 已保存: {output_path}")

    return True

if __name__ == "__main__":
    # 默认处理数据库图标
    default_input = r"C:\Users\12860\xwechat_files\wxid_6n0giour0p1j22_0579\temp\RWTemp\2026-03\8bee60f645f6df7f84bc7e717edf69fa\1042dca0b4ef1a820ef588d402ac29b5.png"
    default_output = r"D:\给欧阳老师生图\2_第二张图\database_icon_no_bg.png"

    # 解析命令行参数
    enhance = False
    scale = 1
    input_path = None
    output_path = None

    i = 1
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg == "--enhance" or arg == "-e":
            enhance = True
        elif arg == "--scale" or arg == "-s":
            i += 1
            scale = int(sys.argv[i])
        elif input_path is None:
            input_path = arg
        elif output_path is None:
            output_path = arg
        i += 1

    # 如果没有提供输入路径，使用默认
    if input_path is None:
        input_path = default_input
        output_path = default_output

    print("="*60)
    print("去背景 + 增强清晰度工具")
    print("="*60)
    print(f"\n输入: {input_path}")
    if enhance:
        print("模式: 增强清晰度")
    if scale > 1:
        print(f"放大: {scale}x")

    if remove_background(input_path, output_path, enhance, scale):
        print("\n完成！")
    else:
        print("\n失败！")

    print("\n使用方法:")
    print("  python remove_bg.py <输入> [输出] [选项]")
    print("\n选项:")
    print("  --enhance, -e    增强清晰度（锐化、对比度）")
    print("  --scale N, -s N  放大N倍（1/2/4）")
    print("\n示例:")
    print('  python remove_bg.py "icon.png"')
    print('  python remove_bg.py "icon.png" --enhance')
    print('  python remove_bg.py "icon.png" --scale 2')
    print('  python remove_bg.py "icon.png" "output.png" --enhance --scale 2')
