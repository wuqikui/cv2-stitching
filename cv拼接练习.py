import cv2
import numpy as np
import os
from PIL import Image, ImageDraw, ImageFont

class FeatureBasedStitcher:
    def __init__(self):
        self.orb = cv2.ORB_create(5000)

        FLANN_INDEX_LSH = 6
        index_params = dict(algorithm=FLANN_INDEX_LSH,
                            table_number=6,
                            key_size=12,
                            multi_probe_level=1)
        search_params = dict(checks=50)
        self.matcher = cv2.FlannBasedMatcher(index_params, search_params)

    def stitch(self, left_img, right_img, ratio_thresh=0.75):
        """拼接主函数"""
        # 1. 特征检测与匹配
        kp_left, des_left = self.orb.detectAndCompute(left_img, None)
        kp_right, des_right = self.orb.detectAndCompute(right_img, None)

        if des_left is None or des_right is None or len(des_left) < 4 or len(des_right) < 4:
            raise Exception("Not enough features found in one or both images to perform stitching.")

        matches = self.matcher.knnMatch(des_left, des_right, k=2)

        # 2. 应用Lowe's Ratio Test筛选优质匹配点
        good_matches = []
        for m, n in matches:
            if m.distance < ratio_thresh * n.distance:
                good_matches.append(m)

        if len(good_matches) < 4:
            raise Exception("Not enough good matches found between the images.")

        # 3. 计算单应性矩阵
        src_pts = np.float32([kp_left[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp_right[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

        # 4. 图像透视变换与拼接
        height_left, width_left = left_img.shape[:2]
        height_right, width_right = right_img.shape[:2]

        # 计算左图变换后的角点
        corners_left = np.float32([[0, 0], [0, height_left],
                                   [width_left, height_left], [width_left, 0]]).reshape(-1, 1, 2)
        warped_corners = cv2.perspectiveTransform(corners_left, H)

        all_corners = np.concatenate((warped_corners.reshape(-1, 2),
                                      np.float32([[0, 0], [0, height_right],
                                                  [width_right, height_right], [width_right, 0]])), axis=0)

        # 计算画布偏移量
        x_min, y_min = np.int32(all_corners.min(axis=0) - 0.5)
        x_max, y_max = np.int32(all_corners.max(axis=0) + 0.5)
        translation = np.array([[1, 0, -x_min],
                                [0, 1, -y_min],
                                [0, 0, 1]])

        output_width = int(x_max - x_min)
        output_height = int(y_max - y_min)
        H_translated = translation.dot(H)

        # 变换左图
        warped_left = cv2.warpPerspective(left_img, H_translated, (output_width, output_height))

        # 创建右图在最终画布上的位置
        warped_right = np.zeros((output_height, output_width, 3), dtype=np.uint8)
        warped_right[-y_min:-y_min + height_right, -x_min:-x_min + width_right] = right_img

        # 创建掩码
        mask_left = np.ones((height_left, width_left), dtype=np.uint8) * 255
        warped_mask_left = cv2.warpPerspective(mask_left, H_translated, (output_width, output_height))
        mask_right = np.zeros((output_height, output_width), dtype=np.uint8)
        mask_right[-y_min:-y_min + height_right, -x_min:-x_min + width_right] = 255

        # 5. 使用简化的融合方法
        result = self.simple_blend(warped_left, warped_right, warped_mask_left, mask_right)

        # 裁剪黑色边框
        result = self.crop_black_borders(result)

        return result, good_matches

    def simple_blend(self, img1, img2, mask1, mask2):
        """简化的线性混合方法"""
        # 找到重叠区域
        overlap = cv2.bitwise_and(mask1, mask2)

        # 创建结果图像
        result = np.zeros_like(img1)

        # 非重叠区域直接复制
        result[mask1 > 0] = img1[mask1 > 0]
        result[mask2 > 0] = img2[mask2 > 0]

        # 重叠区域进行线性混合
        overlap_mask = overlap > 0
        if np.any(overlap_mask):
            # 计算重叠区域的权重（基于到边界的距离）
            dist_transform1 = cv2.distanceTransform(mask1, cv2.DIST_L2, 5)
            dist_transform2 = cv2.distanceTransform(mask2, cv2.DIST_L2, 5)

            # 归一化权重
            total_dist = dist_transform1 + dist_transform2
            total_dist[total_dist == 0] = 1  # 避免除零

            weight1 = dist_transform1 / total_dist
            weight2 = dist_transform2 / total_dist

            # 扩展到3通道
            weight1_3ch = np.stack([weight1] * 3, axis=2)
            weight2_3ch = np.stack([weight2] * 3, axis=2)

            # 线性混合
            blended = img1.astype(np.float32) * weight1_3ch + img2.astype(np.float32) * weight2_3ch
            result[overlap_mask] = blended[overlap_mask].astype(np.uint8)

        return result

    def crop_black_borders(self, img, threshold=10):
        """裁剪掉图像周围的黑色边框"""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        _, thresh = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

        # 找到非零区域的边界
        coords = np.column_stack(np.where(thresh > 0))
        if len(coords) == 0:
            return img

        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)

        return img[y_min:y_max + 1, x_min:x_max + 1]


def create_comparison_image(images, titles, output_path):
    """创建一个对比图像，用于查看原始图像和拼接结果"""

    # 计算总尺寸
    max_height = max(img.shape[0] for img in images)
    total_width = sum(img.shape[1] for img in images) + 50 * (len(images) - 1)

    # 创建空白画布
    result = Image.new('RGB', (total_width, max_height + 80), color='white')
    draw = ImageDraw.Draw(result)

    # 尝试加载字体
    try:
        font = ImageFont.truetype("arial.ttf", 30)
    except:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 30)
        except:
            font = ImageFont.load_default()

    # 粘贴图像并添加标题
    x_offset = 0
    for i, (img, title) in enumerate(zip(images, titles)):
        # 转换颜色空间（BGR到RGB）
        if len(img.shape) == 3:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

        pil_img = Image.fromarray(img_rgb)
        result.paste(pil_img, (x_offset, 50))

        # 添加标题
        bbox = draw.textbbox((0, 0), title, font=font)
        text_width = bbox[2] - bbox[0]
        text_x = x_offset + (img.shape[1] - text_width) // 2
        draw.text((text_x, 10), title, fill='black', font=font)

        x_offset += img.shape[1] + 50

    result.save(output_path)
    print(f"Comparison image saved as: {output_path}")


# 使用示例
if __name__ == "__main__":
    # 读取左右图像
    left_path = 'left.jpg'
    right_path = 'right.jpg'

    left = cv2.imread(left_path)
    right = cv2.imread(right_path)

    # 确保图像被正确读取
    if left is None or right is None:
        print("Error: Could not load images. Please check the file paths.")
        print(f"Left image exists: {os.path.exists(left_path)}")
        print(f"Right image exists: {os.path.exists(right_path)}")
        exit()

    print(f"Left image shape: {left.shape}")
    print(f"Right image shape: {right.shape}")

    # 初始化拼接器并执行拼接
    stitcher = FeatureBasedStitcher()
    try:
        panorama, matches = stitcher.stitch(left, right)

        print(f"Found {len(matches)} good matches.")
        print(f"Panorama shape: {panorama.shape}")

        # 保存结果
        cv2.imwrite('seamless_panorama1.jpg', panorama)
        print("Panorama saved successfully as 'seamless_panorama.jpg'!")

        # 创建对比图像
        create_comparison_image([left, right, panorama],
                                ['Left Image', 'Right Image', 'Stitched Panorama'],
                                'comparison_result1.jpg')

        print("All processing completed successfully!")
        print("Check the generated files:")
        print("- seamless_panorama.jpg (final stitched panorama)")
        print("- comparison_result.jpg (comparison of all images)")

    except Exception as e:
        print(f"Stitching failed: {e}")
        import traceback

        traceback.print_exc()