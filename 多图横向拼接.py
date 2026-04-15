import cv2
import numpy as np
from typing import List, Optional, Tuple
import os

class MultiImageStitcher:
    """
    多图横向拼接器
    支持连续拼接2张及以上图像
    """
    def __init__(self, feature_type: str = "orb",
                 match_ratio: float = 0.75,
                 blend_method: str = "linear"):
        """
        初始化拼接器
        参数:
        -----------
        feature_type : str
            特征类型: "orb"或"sift"
        match_ratio : float
            匹配筛选比例阈值
        blend_method : str
            融合方法: "linear"或"multiband"
        """
        self.feature_type = feature_type
        self.match_ratio = match_ratio
        self.blend_method = blend_method

        # 初始化特征检测器
        if feature_type == "orb":
            self.detector = cv2.ORB_create(5000)
        else:  # sift
            self.detector = cv2.SIFT_create()

        # 初始化匹配器
        if feature_type == "orb":
            index_params = dict(algorithm=6, table_number=6,
                                key_size=12, multi_probe_level=1)
        else:  # sift
            index_params = dict(algorithm=1, trees=5)
        search_params = dict(checks=50)
        self.matcher = cv2.FlannBasedMatcher(index_params, search_params)

    def extract_features(self, image: np.ndarray) -> Tuple[List, np.ndarray]:
        """提取图像特征"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = self.detector.detectAndCompute(gray, None)
        return keypoints, descriptors

    def match_features(self, des1: np.ndarray, des2: np.ndarray) -> List:
        """匹配特征点"""
        if des1 is None or des2 is None or len(des1) < 4 or len(des2) < 4:
            return []

        # 对ORB特征使用汉明距离，SIFT使用欧氏距离
        if self.feature_type == "orb":
            matches = self.matcher.knnMatch(des1, des2, k=2)
        else:
            matches = self.matcher.knnMatch(des1.astype(np.float32),
                                            des2.astype(np.float32), k=2)

        # 应用比率测试筛选优质匹配
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < self.match_ratio * n.distance:
                    good_matches.append(m)

        return good_matches

    def stitch_pair(self, img1: np.ndarray, img2: np.ndarray) -> Optional[np.ndarray]:
        """拼接一对图像"""
        # 提取特征
        kp1, des1 = self.extract_features(img1)
        kp2, des2 = self.extract_features(img2)

        if des1 is None or des2 is None or len(des1) < 4 or len(des2) < 4:
            return None

        # 特征匹配
        matches = self.match_features(des1, des2)
        if len(matches) < 4:
            return None

        # 计算单应性矩阵
        src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

        if H is None:
            return None

        # 变换图像
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]

        # 计算变换后图像的边界
        corners1 = np.float32([[0, 0], [0, h1], [w1, h1], [w1, 0]]).reshape(-1, 1, 2)
        warped_corners = cv2.perspectiveTransform(corners1, H)

        all_corners = np.concatenate([warped_corners.reshape(-1, 2),
                                      [[0, 0], [0, h2], [w2, h2], [w2, 0]]], axis=0)

        # 计算画布大小和偏移
        x_min, y_min = np.int32(all_corners.min(axis=0) - 0.5)
        x_max, y_max = np.int32(all_corners.max(axis=0) + 0.5)

        translation = np.array([[1, 0, -x_min],
                                [0, 1, -y_min],
                                [0, 0, 1]])

        H_translated = translation.dot(H)
        output_size = (int(x_max - x_min), int(y_max - y_min))

        # 变换第一张图像
        warped_img1 = cv2.warpPerspective(img1, H_translated, output_size)

        # 放置第二张图像
        warped_img2 = np.zeros((output_size[1], output_size[0], 3), dtype=np.uint8)
        warped_img2[-y_min:-y_min + h2, -x_min:-x_min + w2] = img2

        # 融合图像
        result = self.blend_images(warped_img1, warped_img2)

        return result

    def blend_images(self, img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
        """融合两张图像"""
        if self.blend_method == "multiband":
            return self.multiband_blend(img1, img2)
        else:  # 默认使用线性混合
            return self.linear_blend(img1, img2)

    def linear_blend(self, img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
        """线性混合"""
        # 创建掩码
        mask1 = np.any(img1 > 0, axis=2).astype(np.uint8) * 255
        mask2 = np.any(img2 > 0, axis=2).astype(np.uint8) * 255

        # 计算重叠区域
        overlap = cv2.bitwise_and(mask1, mask2)

        if np.sum(overlap) == 0:
            # 无重叠区域，直接叠加
            result = img1.copy()
            result[mask2 > 0] = img2[mask2 > 0]
            return result

        # 计算距离变换
        dist1 = cv2.distanceTransform(mask1, cv2.DIST_L2, 5)
        dist2 = cv2.distanceTransform(mask2, cv2.DIST_L2, 5)

        # 避免除零
        dist1 = np.maximum(dist1, 0.1)
        dist2 = np.maximum(dist2, 0.1)

        # 计算权重
        weight1 = dist1 / (dist1 + dist2)
        weight2 = 1.0 - weight1

        # 线性混合
        result = np.zeros_like(img1, dtype=np.float32)
        for c in range(3):
            result[:, :, c] = img1[:, :, c].astype(np.float32) * weight1 + \
                              img2[:, :, c].astype(np.float32) * weight2

        return np.clip(result, 0, 255).astype(np.uint8)

    def multiband_blend(self, img1: np.ndarray, img2: np.ndarray, levels: int = 4) -> np.ndarray:
        """多频带混合"""
        # 创建掩码
        mask1 = np.any(img1 > 0, axis=2).astype(np.float32)
        mask2 = np.any(img2 > 0, axis=2).astype(np.float32)

        # 构建高斯金字塔
        gauss_pyr1 = [img1.astype(np.float32)]
        gauss_pyr2 = [img2.astype(np.float32)]
        mask_pyr1 = [mask1]
        mask_pyr2 = [mask2]

        for _ in range(levels - 1):
            gauss_pyr1.append(cv2.pyrDown(gauss_pyr1[-1]))
            gauss_pyr2.append(cv2.pyrDown(gauss_pyr2[-1]))
            mask_pyr1.append(cv2.pyrDown(mask_pyr1[-1]))
            mask_pyr2.append(cv2.pyrDown(mask_pyr2[-1]))

        # 构建拉普拉斯金字塔
        laplacian_pyr1 = [gauss_pyr1[-1]]
        laplacian_pyr2 = [gauss_pyr2[-1]]

        for i in range(levels - 1, 0, -1):
            size = (gauss_pyr1[i - 1].shape[1], gauss_pyr1[i - 1].shape[0])
            expanded1 = cv2.pyrUp(gauss_pyr1[i], dstsize=size)
            expanded2 = cv2.pyrUp(gauss_pyr2[i], dstsize=size)

            laplacian1 = gauss_pyr1[i - 1] - expanded1
            laplacian2 = gauss_pyr2[i - 1] - expanded2

            laplacian_pyr1.insert(0, laplacian1)
            laplacian_pyr2.insert(0, laplacian2)

        # 混合金字塔
        blended_pyr = []
        for i in range(levels):
            # 扩展掩码到3通道
            mask1_expanded = np.stack([mask_pyr1[i]] * 3, axis=2)
            mask2_expanded = np.stack([mask_pyr2[i]] * 3, axis=2)

            # 归一化权重
            mask_sum = mask1_expanded + mask2_expanded
            mask_sum[mask_sum == 0] = 1

            weight1 = mask1_expanded / mask_sum
            weight2 = mask2_expanded / mask_sum

            # 混合
            blended = laplacian_pyr1[i] * weight1 + laplacian_pyr2[i] * weight2
            blended_pyr.append(blended)

        # 重建图像
        result = blended_pyr[-1]
        for i in range(levels - 2, -1, -1):
            result = cv2.pyrUp(result, dstsize=(blended_pyr[i].shape[1], blended_pyr[i].shape[0]))
            result = result + blended_pyr[i]

        return np.clip(result, 0, 255).astype(np.uint8)

    def crop_black_borders(self, image: np.ndarray, threshold: int = 10) -> np.ndarray:
        """裁剪黑色边框"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

        # 找到非零像素的边界
        coords = np.column_stack(np.where(binary > 0))
        if len(coords) == 0:
            return image

        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)

        return image[y_min:y_max + 1, x_min:x_max + 1]

    def stitch_multiple(self, images: List[np.ndarray],
                        crop_result: bool = True) -> Optional[np.ndarray]:
        """
        拼接多张图像

        参数:
        -----------
        images : List[np.ndarray]
            按顺序排列的图像列表
        crop_result : bool
            是否裁剪黑色边框

        返回:
        -----------
        np.ndarray: 拼接结果
        """
        if len(images) < 2:
            raise ValueError("至少需要2张图像进行拼接")

        print(f"开始拼接 {len(images)} 张图像...")

        # 从第一张图像开始
        panorama = images[0].copy()

        for i in range(1, len(images)):
            print(f"正在拼接第 {i + 1} 张图像 (已拼接 {i} 张)...")

            # 获取当前图像
            current_img = images[i]

            # 拼接当前图像到全景图
            try:
                new_panorama = self.stitch_pair(panorama, current_img)

                if new_panorama is None:
                    print(f"警告: 第 {i + 1} 张图像拼接失败，跳过")
                    continue

                panorama = new_panorama
                print(f"  图像大小: {panorama.shape}")

            except Exception as e:
                print(f"  错误: {str(e)}")
                continue

        # 裁剪黑色边框
        if crop_result:
            panorama = self.crop_black_borders(panorama)
            print(f"最终全景图大小: {panorama.shape}")

        return panorama

    def stitch_from_paths(self, image_paths: List[str],
                          crop_result: bool = True) -> Optional[np.ndarray]:
        """
        从文件路径拼接多张图像

        参数:
        -----------
        image_paths : List[str]
            图像文件路径列表
        crop_result : bool

        返回:
        -----------
        np.ndarray: 拼接结果
        """
        images = []
        for i, path in enumerate(image_paths):
            if not os.path.exists(path):
                print(f"错误: 文件不存在 {path}")
                continue

            img = cv2.imread(path)
            if img is None:
                print(f"错误: 无法读取图像 {path}")
                continue

            images.append(img)
            print(f"加载图像 {i + 1}/{len(image_paths)}: {path} ({img.shape})")

        if len(images) < 2:
            print("错误: 至少需要2张有效图像")
            return None

        return self.stitch_multiple(images, crop_result)

    def create_panorama_grid(self, images: List[np.ndarray],
                             panorama: np.ndarray,
                             output_path: str = "panorama_grid.jpg"):
        """创建包含原始图像和全景图的网格图"""
        # 计算网格布局
        n = len(images)
        cols = min(3, n)  # 每行最多3张
        rows = (n + cols - 1) // cols

        # 计算缩略图大小
        thumb_height = 200
        thumb_widths = []
        for img in images:
            aspect = img.shape[1] / img.shape[0]
            thumb_widths.append(int(thumb_height * aspect))

        # 计算网格大小
        grid_width = max(sum(thumb_widths[:cols]), panorama.shape[1] // 4)
        grid_height = thumb_height * rows + 30 + panorama.shape[0] // 4

        # 创建网格图
        grid = np.ones((grid_height, grid_width, 3), dtype=np.uint8) * 255

        # 添加原始图像
        y_offset = 10
        for i, img in enumerate(images):
            row = i // cols
            col = i % cols

            # 计算位置
            x_offset = 10
            for j in range(col):
                x_offset += thumb_widths[row * cols + j] + 10

            # 调整缩略图大小
            thumb = cv2.resize(img, (thumb_widths[i], thumb_height))

            # 添加到网格
            h, w = thumb.shape[:2]
            grid[y_offset + row * thumb_height:y_offset + row * thumb_height + h,
            x_offset:x_offset + w] = thumb

            # 添加编号
            cv2.putText(grid, f"Image {i + 1}",
                        (x_offset + 5, y_offset + row * thumb_height + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # 添加全景图
        pano_height = panorama.shape[0] // 4
        pano_width = panorama.shape[1] // 4
        pano_resized = cv2.resize(panorama, (pano_width, pano_height))

        pano_y = grid_height - pano_height - 10
        pano_x = (grid_width - pano_width) // 2

        grid[pano_y:pano_y + pano_height, pano_x:pano_x + pano_width] = pano_resized
        cv2.putText(grid, "Final Panorama", (pano_x + 10, pano_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

        # 保存网格图
        cv2.imwrite(output_path, grid)
        print(f"网格图已保存: {output_path}")

        return grid


# 主函数示例
def main():
    """使用示例"""
    # 示例1: 从文件路径拼接
    image_paths = [
        "img_3.jpg",
        "img_4.jpg",
        #"image3.jpg",
        #"image4.jpg"
    ]

    # 检查文件是否存在
    valid_paths = []
    for path in image_paths:
        if os.path.exists(path):
            valid_paths.append(path)
        else:
            print(f"警告: 文件不存在 {path}")

    if len(valid_paths) >= 2:
        # 创建拼接器
        stitcher = MultiImageStitcher(
            feature_type="orb",  # 使用ORB特征，速度更快
            match_ratio=0.75,  # 匹配筛选阈值
            blend_method="linear"  # 使用线性混合
        )

        # 拼接图像
        panorama = stitcher.stitch_from_paths(valid_paths, crop_result=True)

        if panorama is not None:
            # 保存结果
            cv2.imwrite("multi_panorama.jpg", panorama)
            print(f"全景图已保存: multi_panorama.jpg ({panorama.shape})")

            # 加载原始图像创建网格图
            images = [cv2.imread(path) for path in valid_paths]
            stitcher.create_panorama_grid(images, panorama, "panorama_grid.jpg")

    # 示例2: 直接使用图像数组拼接
    print("\n--- 示例2: 使用图像数组 ---")
    test_images = []
    for i in range(4):  # 假设有4张测试图像
        # 创建简单的测试图像
        img = np.zeros((300, 400, 3), dtype=np.uint8)
        cv2.putText(img, f"Image {i + 1}", (50, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
        test_images.append(img)

    if len(test_images) >= 2:
        stitcher = MultiImageStitcher()
        panorama = stitcher.stitch_multiple(test_images)

        if panorama is not None:
            cv2.imwrite("test_panorama.jpg", panorama)
            print(f"测试全景图已保存: test_panorama.jpg")


if __name__ == "__main__":
    main()