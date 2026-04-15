import cv2
import numpy as np
from typing import List, Optional, Tuple
import os

class GridStitcher:
    """
    二维网格拼接器
    支持m列×n行的图像网格拼接
    """
    def __init__(self, feature_type: str = "orb", match_ratio: float = 0.75):
        """初始化拼接器"""
        self.feature_type = feature_type
        self.match_ratio = match_ratio

        if feature_type == "orb":
            self.detector = cv2.ORB_create(2000)
        else:  # sift
            self.detector = cv2.SIFT_create()

        if feature_type == "orb":
            index_params = dict(algorithm=6, table_number=6,
                                key_size=12, multi_probe_level=1)
        else:
            index_params = dict(algorithm=1, trees=5)
        self.matcher = cv2.FlannBasedMatcher(index_params, dict(checks=50))

    def _extract_features(self, image: np.ndarray) -> Tuple[List, np.ndarray]:
        """提取图像特征"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        kp, des = self.detector.detectAndCompute(gray, None)
        return kp, des

    def _match_images(self, img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
        """匹配一对图像并返回变换矩阵"""
        kp1, des1 = self._extract_features(img1)
        kp2, des2 = self._extract_features(img2)

        if des1 is None or des2 is None or len(des1) < 4 or len(des2) < 4:
            return None

        # 特征匹配
        matches = self.matcher.knnMatch(des1, des2, k=2)
        good_matches = []
        for m, n in matches:
            if m.distance < self.match_ratio * n.distance:
                good_matches.append(m)

        if len(good_matches) < 4:
            return None

        # 计算单应性矩阵
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

        return H

    def _warp_image(self, img: np.ndarray, H: np.ndarray,
                    target_size: tuple, offset: tuple) -> Tuple[np.ndarray, np.ndarray]:
        """透视变换图像到目标画布"""
        h, w = img.shape[:2]
        warped = cv2.warpPerspective(img, H, target_size)

        # 创建掩码
        mask = np.ones((h, w), dtype=np.uint8) * 255
        warped_mask = cv2.warpPerspective(mask, H, target_size)

        return warped, warped_mask

    def _blend_pair(self, img1: np.ndarray, img2: np.ndarray,
                    mask1: np.ndarray, mask2: np.ndarray) -> np.ndarray:
        """混合两张图像"""
        result = np.zeros_like(img1)

        # 非重叠区域
        result[mask1 > 0] = img1[mask1 > 0]
        result[mask2 > 0] = img2[mask2 > 0]

        # 重叠区域
        overlap = cv2.bitwise_and(mask1, mask2)
        overlap_mask = overlap > 0

        if np.any(overlap_mask):
            # 距离变换计算权重
            dist1 = cv2.distanceTransform(mask1, cv2.DIST_L2, 5)
            dist2 = cv2.distanceTransform(mask2, cv2.DIST_L2, 5)
            dist1, dist2 = np.maximum(dist1, 0.1), np.maximum(dist2, 0.1)

            weight1 = dist1 / (dist1 + dist2)
            weight2 = 1.0 - weight1

            # 线性混合
            blended = img1.astype(np.float32) * weight1[:, :, None] + \
                      img2.astype(np.float32) * weight2[:, :, None]
            result[overlap_mask] = blended[overlap_mask].astype(np.uint8)

        return result

    def stitch_row(self, row_images: List[np.ndarray]) -> np.ndarray:
        """拼接一行图像（横向拼接）"""
        if len(row_images) == 1:
            return row_images[0]

        result = row_images[0]
        for i in range(1, len(row_images)):
            H = self._match_images(row_images[i], result)
            if H is None:
                print(f"警告: 行中第{i + 1}张图拼接失败，跳过")
                continue

            h1, w1 = result.shape[:2]
            h2, w2 = row_images[i].shape[:2]

            # 计算画布大小
            corners1 = np.float32([[0, 0], [0, h1], [w1, h1], [w1, 0]]).reshape(-1, 1, 2)
            warped_corners = cv2.perspectiveTransform(corners1, H)
            all_corners = np.concatenate([warped_corners.reshape(-1, 2),
                                          [[0, 0], [0, h2], [w2, h2], [w2, 0]]], axis=0)

            x_min, y_min = np.int32(all_corners.min(axis=0) - 0.5)
            x_max, y_max = np.int32(all_corners.max(axis=0) + 0.5)

            translation = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]])
            H_final = translation.dot(H)
            canvas_size = (int(x_max - x_min), int(y_max - y_min))

            # 变换左图
            warped_left, mask1 = self._warp_image(result, H_final, canvas_size, (-x_min, -y_min))

            # 放置右图
            warped_right = np.zeros((canvas_size[1], canvas_size[0], 3), dtype=np.uint8)
            mask2 = np.zeros(canvas_size[::-1], dtype=np.uint8)
            warped_right[-y_min:-y_min + h2, -x_min:-x_min + w2] = row_images[i]
            mask2[-y_min:-y_min + h2, -x_min:-x_min + w2] = 255

            # 混合
            result = self._blend_pair(warped_left, warped_right, mask1, mask2)

        return result

    def stitch_column(self, col_images: List[np.ndarray]) -> np.ndarray:
        """拼接一列图像（纵向拼接）"""
        if len(col_images) == 1:
            return col_images[0]

        # 纵向拼接可转换为横向拼接：将每张图旋转90度
        rotated = [cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE) for img in col_images]
        stitched = self.stitch_row(rotated)

        # 旋转回来
        return cv2.rotate(stitched, cv2.ROTATE_90_COUNTERCLOCKWISE)

    def stitch_grid(self, grid: List[List[np.ndarray]],
                    crop_result: bool = True) -> np.ndarray:
        """
        拼接二维图像网格

        参数:
        -----------
        grid : List[List[np.ndarray]]
            图像网格，grid[row][col] 表示第row行第col列的图像
        crop_result : bool
            是否裁剪黑色边框

        返回:
        -----------
        np.ndarray: 拼接结果
        """
        n_rows = len(grid)
        if n_rows == 0:
            raise ValueError("网格不能为空")

        n_cols = len(grid[0])
        if n_cols < 2:
            raise ValueError("每行至少需要2列图像")

        print(f"开始拼接 {n_rows}×{n_cols} 图像网格...")

        # 1. 逐行拼接
        print("步骤1: 逐行拼接...")
        row_panoramas = []
        for r in range(n_rows):
            print(f"  拼接第 {r + 1}/{n_rows} 行...")
            if len(grid[r]) != n_cols:
                raise ValueError(f"第{r + 1}行列数不一致")
            row_panorama = self.stitch_row(grid[r])
            row_panoramas.append(row_panorama)

        # 2. 纵向拼接所有行
        print("步骤2: 纵向拼接所有行...")
        final_panorama = self.stitch_column(row_panoramas)

        # 3. 裁剪黑色边框
        if crop_result:
            print("步骤3: 裁剪边框...")
            final_panorama = self._crop_borders(final_panorama)

        print(f"拼接完成! 最终大小: {final_panorama.shape}")
        return final_panorama

    def _crop_borders(self, image: np.ndarray, threshold: int = 10) -> np.ndarray:
        """裁剪黑色边框"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        coords = np.column_stack(np.where(binary > 0))

        if len(coords) == 0:
            return image

        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)

        return image[y_min:y_max + 1, x_min:x_max + 1]

    def stitch_grid_from_paths(self, grid_paths: List[List[str]],
                               crop_result: bool = True) -> Optional[np.ndarray]:
        """
        从文件路径拼接二维网格

        参数:
        -----------
        grid_paths : List[List[str]]
            图像文件路径网格
        crop_result : bool

        返回:
        -----------
        np.ndarray: 拼接结果
        """
        n_rows = len(grid_paths)
        n_cols = len(grid_paths[0]) if n_rows > 0 else 0

        print(f"加载 {n_rows}×{n_cols} 图像网格...")

        # 加载所有图像
        grid = []
        for r in range(n_rows):
            row_images = []
            for c in range(n_cols):
                path = grid_paths[r][c]
                if not os.path.exists(path):
                    print(f"错误: 文件不存在 {path}")
                    return None

                img = cv2.imread(path)
                if img is None:
                    print(f"错误: 无法读取图像 {path}")
                    return None

                row_images.append(img)
                print(f"  加载 [{r + 1},{c + 1}]: {os.path.basename(path)} {img.shape}")

            grid.append(row_images)

        return self.stitch_grid(grid, crop_result)


# 主函数示例
def main():
    """二维网格拼接示例"""
    # 定义3行4列的图像网格
    grid_paths = [
        ["img_11.jpg", "img_12.jpg", "img_13.jpg"],  # 第1行
        ["img_21.jpg", "img_22.jpg", "img_23.jpg"],  # 第2行
        #["img_31.jpg", "img_32.jpg", "img_33.jpg", "img_34.jpg"]  # 第3行
    ]

    # 检查文件是否存在
    n_rows, n_cols = len(grid_paths), len(grid_paths[0])
    valid_paths = []

    for r in range(n_rows):
        valid_row = []
        for c in range(n_cols):
            path = grid_paths[r][c]
            if os.path.exists(path):
                valid_row.append(path)
            else:
                print(f"警告: 文件不存在 {path}")
                valid_row.append(None)  # 或使用占位图像
        valid_paths.append(valid_row)

    # 创建拼接器
    stitcher = GridStitcher(
        feature_type="orb",  # 使用ORB特征（速度快）
        match_ratio=0.75  # 匹配筛选阈值
    )

    # 执行拼接
    try:
        panorama = stitcher.stitch_grid_from_paths(valid_paths, crop_result=True)

        if panorama is not None:
            # 保存结果
            cv2.imwrite("../grid_panorama.jpg", panorama)
            print(f"网格拼接完成! 结果保存为: grid_panorama.jpg")

            # 显示结果
            h, w = panorama.shape[:2]
            print(f"全景图大小: {w}×{h} 像素")

            # 显示缩放后的预览
            preview_size = (min(800, w), min(600, h))
            preview = cv2.resize(panorama, preview_size)
            cv2.imshow("Grid Panorama", preview)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    except Exception as e:
        print(f"拼接失败: {e}")
        import traceback
        traceback.print_exc()


def test_with_sample_images():
    """使用示例图像测试"""
    # 创建3×3的测试图像网格
    n_rows, n_cols = 3, 4
    grid = []

    for r in range(n_rows):
        row = []
        for c in range(n_cols):
            # 创建测试图像（每张图有不同背景和编号）
            img = np.zeros((300, 400, 3), dtype=np.uint8)
            color = (r * 60, c * 60, 100)  # 根据位置改变颜色
            img[:] = color

            # 添加位置标识
            text = f"R{r + 1}C{c + 1}"
            cv2.putText(img, text, (50, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

            # 添加一些特征点（模拟重叠区域）
            cv2.circle(img, (350, 100), 20, (0, 255, 255), -1)  # 右上角
            cv2.circle(img, (50, 200), 20, (255, 0, 255), -1)  # 左下角

            row.append(img)
        grid.append(row)

    # 保存测试图像
    for r in range(n_rows):
        for c in range(n_cols):
            cv2.imwrite(f"test_grid_r{r + 1}_c{c + 1}.jpg", grid[r][c])

    # 执行拼接
    stitcher = GridStitcher()
    panorama = stitcher.stitch_grid(grid, crop_result=True)

    if panorama is not None:
        cv2.imwrite("test_grid_result.jpg", panorama)
        print(f"测试完成! 结果保存为: test_grid_result.jpg")

        # 创建网格展示
        canvas_h = 300 * n_rows
        canvas_w = 400 * n_cols
        canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 255

        for r in range(n_rows):
            for c in range(n_cols):
                y, x = r * 300, c * 400
                canvas[y:y + 300, x:x + 400] = grid[r][c]

        cv2.imwrite("test_grid_input.jpg", canvas)
        print(f"输入网格保存为: test_grid_input.jpg")


if __name__ == "__main__":
    # 选择运行模式
    mode = "real"  # 可改为"real"使用真实图像

    if mode == "real":
        main()
    else:
        test_with_sample_images()