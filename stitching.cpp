#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <memory>
#include <fstream>
// OpenCV
#include <opencv2/opencv.hpp>
#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/features2d.hpp>

using namespace std;
using namespace cv;

// 调试信息结构体
struct DebugInfo {
    int totalMatches = 0;
    int inlierCount = 0;
    float inlierRatio = 0.0f;
    Size canvasSize;
    Point2f offset;
    Mat homographyMatrix;
    vector<DMatch> goodMatches;

    void print() const {
        cout << "调试信息：" << endl;
        cout << "  - 总匹配点数: " << totalMatches << endl;
        cout << "  - 内点数量: " << inlierCount << endl;
        cout << "  - 内点比例: " << (inlierRatio * 100) << "%" << endl;
        cout << "  - 画布尺寸: " << canvasSize.width << "x" << canvasSize.height << endl;
        cout << "  - 偏移量: (" << offset.x << ", " << offset.y << ")" << endl;
    }
};

// 图像拼接结果
struct StitchResult {
    Mat panorama;
    DebugInfo debugInfo;
    bool success = false;
};

// 图像拼接选项
struct StitchOptions {
    int maxFeatures = 5000;
    float matchRatio = 0.75f;
    float ransacThreshold = 5.0f;
    int pyramidLevels = 5;
    string blendMethod = "pyramid";  // pyramid, seam, linear
    bool visualizeMatches = false;
    bool verbose = true;
};

class AdvancedImageStitcher {
private:
    // 特征检测器
    Ptr<Feature2D> orb;

    // 特征匹配器
    Ptr<DescriptorMatcher> matcher;

    // 配置选项
    StitchOptions options;

    // 调试信息
    DebugInfo debugInfo;

public:
    // 构造函数
    AdvancedImageStitcher(const StitchOptions& opts = StitchOptions()) : options(opts) {
        // 初始化ORB特征检测器
        orb = ORB::create(options.maxFeatures);

        // 创建FLANN匹配器
        matcher = FlannBasedMatcher::create();

        if (options.verbose) {
            cout << "高级图像拼接器初始化完成" << endl;
            cout << "配置: 最大特征点=" << options.maxFeatures
                << ", 匹配比例=" << options.matchRatio
                << ", RANSAC阈值=" << options.ransacThreshold << endl;
        }
    }

    // 主拼接函数
    StitchResult stitch(const Mat& leftImg, const Mat& rightImg) {
        StitchResult result;

        try {
            if (options.verbose) {
                cout << "\n开始图像拼接..." << endl;
                cout << "左图尺寸: " << leftImg.cols << "x" << leftImg.rows << endl;
                cout << "右图尺寸: " << rightImg.cols << "x" << rightImg.rows << endl;
            }

            // 1. 特征检测
            vector<KeyPoint> kpLeft, kpRight;
            Mat descLeft, descRight;
            detectAndCompute(leftImg, kpLeft, descLeft);
            detectAndCompute(rightImg, kpRight, descRight);

            if (descLeft.empty() || descRight.empty() || kpLeft.size() < 4 || kpRight.size() < 4) {
                throw runtime_error("图像中未检测到足够的特征点");
            }

            if (options.verbose) {
                cout << "特征检测完成: 左图" << kpLeft.size() << "个特征点, 右图" << kpRight.size() << "个特征点" << endl;
            }

            // 2. 特征匹配
            vector<DMatch> goodMatches = matchFeatures(descLeft, descRight);
            debugInfo.goodMatches = goodMatches;
            debugInfo.totalMatches = static_cast<int>(goodMatches.size());

            if (goodMatches.size() < 4) {
                throw runtime_error("未找到足够的优质匹配点: " + to_string(goodMatches.size()));
            }

            if (options.verbose) {
                cout << "特征匹配完成: 找到" << goodMatches.size() << "个优质匹配点" << endl;
            }

            // 3. 计算单应性矩阵
            Mat H, inlierMask;
            calculateHomography(kpLeft, kpRight, goodMatches, H, inlierMask);

            // 4. 计算画布大小
            Size canvasSize;
            Mat H_final;
            Point2f offset;
            calculateCanvasSize(leftImg, rightImg, H, canvasSize, H_final, offset);
            debugInfo.canvasSize = canvasSize;
            debugInfo.offset = offset;

            if (options.verbose) {
                cout << "画布尺寸: " << canvasSize.width << "x" << canvasSize.height << endl;
                cout << "偏移量: (" << offset.x << ", " << offset.y << ")" << endl;
            }

            // 5. 变换左图
            Mat warpedLeft;
            warpPerspective(leftImg, warpedLeft, H_final, canvasSize, INTER_LINEAR, BORDER_CONSTANT);

            // 6. 将右图放置到画布上
            Mat warpedRight = Mat::zeros(canvasSize, CV_8UC3);
            Rect rightROI(offset.x, offset.y, rightImg.cols, rightImg.rows);
            rightImg.copyTo(warpedRight(rightROI));

            // 7. 创建掩码
            Mat maskLeft = Mat::ones(leftImg.size(), CV_8UC1) * 255;
            Mat warpedMaskLeft;
            warpPerspective(maskLeft, warpedMaskLeft, H_final, canvasSize, INTER_NEAREST);

            Mat maskRight = Mat::zeros(canvasSize, CV_8UC1);
            maskRight(rightROI) = 255;

            // 8. 图像融合
            Mat panorama = blendImages(warpedLeft, warpedRight, warpedMaskLeft, maskRight);

            // 9. 自动裁剪
            panorama = autoCrop(panorama);

            result.panorama = panorama;
            result.debugInfo = debugInfo;
            result.success = true;

            if (options.verbose) {
                cout << "拼接完成! 结果尺寸: " << panorama.cols << "x" << panorama.rows << endl;
            }

        }
        catch (const exception& e) {
            cerr << "拼接失败: " << e.what() << endl;
            result.success = false;
        }

        return result;
    }

    // 多图拼接
    StitchResult stitchMultiple(const vector<Mat>& images) {
        if (images.size() < 2) {
            throw runtime_error("至少需要2张图像进行拼接");
        }

        StitchResult result = stitch(images[0], images[1]);

        for (size_t i = 2; i < images.size() && result.success; ++i) {
            result = stitch(result.panorama, images[i]);
        }

        return result;
    }

    // 可视化特征匹配
    void visualizeMatches(const Mat& img1, const Mat& img2,
        const vector<KeyPoint>& kp1, const vector<KeyPoint>& kp2,
        const vector<DMatch>& matches, const string& outputPath) {
        if (matches.empty()) {
            cerr << "无匹配点可显示" << endl;
            return;
        }

        Mat matchImg;
        drawMatches(img1, kp1, img2, kp2, matches, matchImg,
            Scalar::all(-1), Scalar::all(-1), vector<char>(),
            DrawMatchesFlags::NOT_DRAW_SINGLE_POINTS);

        imwrite(outputPath, matchImg);
        cout << "匹配可视化已保存: " << outputPath << endl;
    }

private:
    // 特征检测和计算
    void detectAndCompute(const Mat& image, vector<KeyPoint>& keypoints, Mat& descriptors) {
        if (image.channels() == 3) {
            Mat gray;
            cvtColor(image, gray, COLOR_BGR2GRAY);
            orb->detectAndCompute(gray, Mat(), keypoints, descriptors);
        }
        else {
            orb->detectAndCompute(image, Mat(), keypoints, descriptors);
        }
    }

    // 特征匹配
    vector<DMatch> matchFeatures(const Mat& desc1, const Mat& desc2) {
        if (desc1.empty() || desc2.empty()) {
            return {};
        }

        vector<vector<DMatch>> knnMatches;
        matcher->knnMatch(desc1, desc2, knnMatches, 2);

        vector<DMatch> goodMatches;
        for (const auto& matchPair : knnMatches) {
            if (matchPair.size() < 2) continue;

            const DMatch& m = matchPair[0];
            const DMatch& n = matchPair[1];

            // Lowe's 比率测试
            if (m.distance < options.matchRatio * n.distance) {
                goodMatches.push_back(m);
            }
        }

        return goodMatches;
    }

    // 计算单应性矩阵
    void calculateHomography(const vector<KeyPoint>& kp1, const vector<KeyPoint>& kp2,
        const vector<DMatch>& matches, Mat& H, Mat& inlierMask) {
        if (matches.size() < 4) {
            throw runtime_error("至少需要4对匹配点来计算单应性矩阵");
        }

        // 提取匹配点坐标
        vector<Point2f> srcPoints, dstPoints;
        for (const auto& match : matches) {
            srcPoints.push_back(kp1[match.queryIdx].pt);
            dstPoints.push_back(kp2[match.trainIdx].pt);
        }

        // 使用RANSAC计算单应性矩阵
        H = findHomography(srcPoints, dstPoints, RANSAC, options.ransacThreshold, inlierMask);

        if (H.empty()) {
            throw runtime_error("无法计算有效的单应性矩阵");
        }

        // 统计内点
        int inlierCount = 0;
        for (int i = 0; i < inlierMask.rows; ++i) {
            if (inlierMask.at<uchar>(i)) inlierCount++;
        }

        debugInfo.inlierCount = inlierCount;
        debugInfo.inlierRatio = matches.size() > 0 ? static_cast<float>(inlierCount) / matches.size() : 0.0f;
        debugInfo.homographyMatrix = H.clone();

        if (options.verbose) {
            cout << "单应性矩阵计算完成: " << inlierCount << "个内点 ("
                << (debugInfo.inlierRatio * 100) << "%)" << endl;
        }
    }

    // 计算画布大小
    void calculateCanvasSize(const Mat& img1, const Mat& img2, const Mat& H,
        Size& canvasSize, Mat& H_final, Point2f& offset) {
        vector<Point2f> corners1 = {
            Point2f(0, 0),
            Point2f(0, img1.rows),
            Point2f(img1.cols, img1.rows),
            Point2f(img1.cols, 0)
        };

        vector<Point2f> corners2 = {
            Point2f(0, 0),
            Point2f(0, img2.rows),
            Point2f(img2.cols, img2.rows),
            Point2f(img2.cols, 0)
        };

        // 变换左图角点
        vector<Point2f> warpedCorners;
        perspectiveTransform(corners1, warpedCorners, H);

        // 合并所有角点
        vector<Point2f> allCorners = warpedCorners;
        allCorners.insert(allCorners.end(), corners2.begin(), corners2.end());

        // 计算边界
        float xMin = INFINITY, yMin = INFINITY;
        float xMax = -INFINITY, yMax = -INFINITY;

        for (const auto& pt : allCorners) {
            xMin = min(xMin, pt.x);
            yMin = min(yMin, pt.y);
            xMax = max(xMax, pt.x);
            yMax = max(yMax, pt.y);
        }

        // 添加边距
        xMin = floor(xMin - 0.5f);
        yMin = floor(yMin - 0.5f);
        xMax = ceil(xMax + 0.5f);
        yMax = ceil(yMax + 0.5f);

        int width = static_cast<int>(xMax - xMin);
        int height = static_cast<int>(yMax - yMin);
        canvasSize = Size(width, height);

        // 创建平移矩阵
        Mat translation = (Mat_<double>(3, 3) << 1, 0, -xMin,
            0, 1, -yMin,
            0, 0, 1);

        H_final = translation * H;
        offset = Point2f(-xMin, -yMin);
    }

    // 高斯金字塔融合
    Mat pyramidBlend(const Mat& img1, const Mat& img2,
        const Mat& mask1, const Mat& mask2) {
        if (options.verbose) {
            cout << "使用金字塔融合 (层数: " << options.pyramidLevels << ")" << endl;
        }

        // 将图像转换为浮点型
        Mat fImg1, fImg2;
        img1.convertTo(fImg1, CV_32F);
        img2.convertTo(fImg2, CV_32F);

        // 构建高斯金字塔
        vector<Mat> gaussian1, gaussian2;
        vector<Mat> maskGauss1, maskGauss2;

        gaussian1.push_back(fImg1.clone());
        gaussian2.push_back(fImg2.clone());

        Mat fMask1, fMask2;
        mask1.convertTo(fMask1, CV_32F, 1.0 / 255.0);
        mask2.convertTo(fMask2, CV_32F, 1.0 / 255.0);

        maskGauss1.push_back(fMask1.clone());
        maskGauss2.push_back(fMask2.clone());

        for (int i = 0; i < options.pyramidLevels - 1; ++i) {
            Mat down1, down2, maskDown1, maskDown2;
            pyrDown(gaussian1.back(), down1);
            pyrDown(gaussian2.back(), down2);
            pyrDown(maskGauss1.back(), maskDown1);
            pyrDown(maskGauss2.back(), maskDown2);

            gaussian1.push_back(down1);
            gaussian2.push_back(down2);
            maskGauss1.push_back(maskDown1);
            maskGauss2.push_back(maskDown2);
        }

        // 构建拉普拉斯金字塔
        vector<Mat> laplacian1, laplacian2;

        for (int i = 0; i < options.pyramidLevels - 1; ++i) {
            Mat up1, up2;
            pyrUp(gaussian1[i + 1], up1, gaussian1[i].size());
            pyrUp(gaussian2[i + 1], up2, gaussian2[i].size());

            laplacian1.push_back(gaussian1[i] - up1);
            laplacian2.push_back(gaussian2[i] - up2);
        }

        // 最后层是高斯金字塔的最顶层
        laplacian1.push_back(gaussian1.back());
        laplacian2.push_back(gaussian2.back());

        // 融合金字塔
        vector<Mat> blendedPyramid;
        for (int i = 0; i < options.pyramidLevels; ++i) {
            int level = options.pyramidLevels - 1 - i;

            if (i < maskGauss1.size() && i < maskGauss2.size()) {
                // 计算权重
                Mat mask1Level = maskGauss1[level] * 255;
                Mat mask2Level = maskGauss2[level] * 255;

                Mat dist1, dist2;
                distanceTransform(mask1Level, dist1, DIST_L2, 3);
                distanceTransform(mask2Level, dist2, DIST_L2, 3);

                // 归一化
                Mat totalDist = dist1 + dist2;
                totalDist.setTo(1.0, totalDist == 0);

                Mat weight1 = dist1 / totalDist;
                Mat weight2 = dist2 / totalDist;

                // 扩展到3通道
                if (img1.channels() == 3) {
                    vector<Mat> weights1(3), weights2(3);
                    for (int c = 0; c < 3; ++c) {
                        weights1[c] = weight1;
                        weights2[c] = weight2;
                    }
                    merge(weights1, weight1);
                    merge(weights2, weight2);
                }

                // 加权融合
                Mat blended = laplacian1[level].mul(weight1) +
                    laplacian2[level].mul(weight2);
                blendedPyramid.push_back(blended);
            }
            else {
                // 简单平均
                Mat blended = (laplacian1[level] + laplacian2[level]) * 0.5f;
                blendedPyramid.push_back(blended);
            }
        }

        // 重构图像
        Mat result = blendedPyramid[0];
        for (int i = 1; i < options.pyramidLevels; ++i) {
            pyrUp(result, result, blendedPyramid[i].size());
            result = result + blendedPyramid[i];
        }

        // 转换为8位
        Mat result8u;
        result.convertTo(result8u, CV_8U);

        return result8u;
    }

    // 最佳接缝线融合
    Mat seamBlend(const Mat& img1, const Mat& img2,
        const Mat& mask1, const Mat& mask2) {
        if (options.verbose) {
            cout << "使用接缝线融合" << endl;
        }

        // 找到重叠区域
        Mat overlap;
        bitwise_and(mask1, mask2, overlap);

        if (countNonZero(overlap) == 0) {
            // 无重叠，直接拼接
            Mat result = img1.clone();
            img2.copyTo(result, mask2);
            return result;
        }

        // 计算梯度差异
        Mat gray1, gray2;
        if (img1.channels() == 3) {
            cvtColor(img1, gray1, COLOR_BGR2GRAY);
            cvtColor(img2, gray2, COLOR_BGR2GRAY);
        }
        else {
            gray1 = img1;
            gray2 = img2;
        }

        Mat gradX1, gradY1, gradX2, gradY2;
        Sobel(gray1, gradX1, CV_32F, 1, 0, 3);
        Sobel(gray1, gradY1, CV_32F, 0, 1, 3);
        Sobel(gray2, gradX2, CV_32F, 1, 0, 3);
        Sobel(gray2, gradY2, CV_32F, 0, 1, 3);

        Mat grad1, grad2;
        magnitude(gradX1, gradY1, grad1);
        magnitude(gradX2, gradY2, grad2);

        // 计算颜色差异
        Mat colorDiff;
        if (img1.channels() == 3) {
            Mat diff = Mat(img1.size(), CV_32FC3);
            img1.convertTo(diff, CV_32F);
            Mat img2f;
            img2.convertTo(img2f, CV_32F);
            diff = abs(diff - img2f);

            vector<Mat> channels;
            split(diff, channels);
            colorDiff = channels[0] + channels[1] + channels[2];
        }
        else {
            Mat img1f, img2f;
            img1.convertTo(img1f, CV_32F);
            img2.convertTo(img2f, CV_32F);
            colorDiff = abs(img1f - img2f);
        }

        // 综合成本
        Mat cost = grad1 + grad2 + colorDiff;

        // 简化版接缝线查找
        Mat seamMask = Mat::zeros(img1.size(), CV_8U);

        for (int col = 0; col < img1.cols; ++col) {
            // 找到重叠区域
            vector<int> overlapRows;
            for (int row = 0; row < img1.rows; ++row) {
                if (overlap.at<uchar>(row, col)) {
                    overlapRows.push_back(row);
                }
            }

            if (!overlapRows.empty()) {
                // 找到最小成本的行
                int minRow = overlapRows[0];
                float minCost = cost.at<float>(minRow, col);

                for (int row : overlapRows) {
                    if (cost.at<float>(row, col) < minCost) {
                        minCost = cost.at<float>(row, col);
                        minRow = row;
                    }
                }

                // 设置接缝线
                for (int row = minRow; row < img1.rows; ++row) {
                    seamMask.at<uchar>(row, col) = 1;
                }
            }
        }

        // 平滑接缝线
        Mat kernel = getStructuringElement(MORPH_RECT, Size(3, 3));
        morphologyEx(seamMask, seamMask, MORPH_CLOSE, kernel);
        morphologyEx(seamMask, seamMask, MORPH_OPEN, kernel);

        // 创建结果
        Mat result = img1.clone();

        if (img1.channels() == 3) {
            vector<Mat> seamChannels(3, seamMask);
            Mat seamMask3C;
            merge(seamChannels, seamMask3C);
            img2.copyTo(result, seamMask3C);
        }
        else {
            img2.copyTo(result, seamMask);
        }

        return result;
    }

    // 线性混合
    Mat linearBlend(const Mat& img1, const Mat& img2,
        const Mat& mask1, const Mat& mask2) {
        if (options.verbose) {
            cout << "使用线性混合" << endl;
        }

        // 找到重叠区域
        Mat overlap;
        bitwise_and(mask1, mask2, overlap);

        // 创建结果图像
        Mat result = Mat::zeros(img1.size(), img1.type());

        // 复制非重叠区域
        img1.copyTo(result, mask1);
        img2.copyTo(result, mask2);

        // 处理重叠区域
        if (countNonZero(overlap) > 0) {
            // 计算距离变换
            Mat dist1, dist2;
            distanceTransform(mask1, dist1, DIST_L2, 5);
            distanceTransform(mask2, dist2, DIST_L2, 5);

            // 计算权重
            Mat totalDist = dist1 + dist2;
            totalDist.setTo(1.0, totalDist == 0);

            Mat weight1 = dist1 / totalDist;
            Mat weight2 = dist2 / totalDist;

            // 转换为浮点型
            Mat img1f, img2f;
            img1.convertTo(img1f, CV_32F);
            img2.convertTo(img2f, CV_32F);

            // 扩展到3通道
            if (img1.channels() == 3) {
                vector<Mat> weights1(3), weights2(3);
                for (int c = 0; c < 3; ++c) {
                    weights1[c] = weight1;
                    weights2[c] = weight2;
                }
                merge(weights1, weight1);
                merge(weights2, weight2);
            }

            // 线性混合
            Mat blended = img1f.mul(weight1) + img2f.mul(weight2);
            blended.convertTo(blended, CV_8U);

            // 复制到结果
            blended.copyTo(result, overlap);
        }

        return result;
    }

    // 图像融合
    Mat blendImages(const Mat& img1, const Mat& img2,
        const Mat& mask1, const Mat& mask2) {
        if (options.blendMethod == "pyramid") {
            return pyramidBlend(img1, img2, mask1, mask2);
        }
        else if (options.blendMethod == "seam") {
            return seamBlend(img1, img2, mask1, mask2);
        }
        else {  // linear
            return linearBlend(img1, img2, mask1, mask2);
        }
    }

    // 自动裁剪
    Mat autoCrop(const Mat& image, int threshold = 10) {
        if (image.empty()) {
            return image;
        }

        Mat gray;
        if (image.channels() == 3) {
            cvtColor(image, gray, COLOR_BGR2GRAY);
        }
        else {
            gray = image.clone();
        }

        // 二值化
        Mat binary;
        threshold(gray, binary, threshold, 255, THRESH_BINARY);

        // 找到非零区域
        vector<Point> nonZeroPoints;
        findNonZero(binary, nonZeroPoints);

        if (nonZeroPoints.empty()) {
            return image;
        }

        // 计算边界框
        Rect bbox = boundingRect(nonZeroPoints);

        if (options.verbose) {
            cout << "裁剪边框: (" << bbox.x << ", " << bbox.y << ") ["
                << bbox.width << "x" << bbox.height << "]" << endl;
        }

        return image(bbox);
    }
};

// 工具函数：创建对比图像
void createComparisonImage(const vector<Mat>& images, const vector<string>& titles,
    const string& outputPath, Size cellSize = Size(0, 0)) {
    if (images.size() != titles.size()) {
        cerr << "错误: 图像和标题数量不匹配" << endl;
        return;
    }

    if (images.empty()) {
        cerr << "错误: 无图像可显示" << endl;
        return;
    }

    // 计算网格布局
    int cols = min(3, static_cast<int>(images.size()));
    int rows = (images.size() + cols - 1) / cols;

    // 计算单元格大小
    int cellWidth = 0, cellHeight = 0;
    for (const auto& img : images) {
        cellWidth = max(cellWidth, img.cols);
        cellHeight = max(cellHeight, img.rows);
    }

    if (cellSize.width > 0 && cellSize.height > 0) {
        cellWidth = cellSize.width;
        cellHeight = cellSize.height;
    }

    // 添加边距
    int margin = 20;
    int titleHeight = 40;
    int infoHeight = 20;

    int canvasWidth = cols * cellWidth + (cols + 1) * margin;
    int canvasHeight = rows * (cellHeight + titleHeight + infoHeight) + (rows + 1) * margin;

    // 创建画布
    Mat canvas(canvasHeight, canvasWidth, CV_8UC3, Scalar(255, 255, 255));

    // 设置字体
    int fontFace = FONT_HERSHEY_SIMPLEX;
    double fontScale = 0.7;
    int thickness = 2;
    int baseline = 0;

    for (size_t i = 0; i < images.size(); ++i) {
        int row = static_cast<int>(i) / cols;
        int col = static_cast<int>(i) % cols;

        int x = col * (cellWidth + margin) + margin;
        int y = row * (cellHeight + titleHeight + infoHeight + margin) + margin;

        // 调整图像大小
        Mat resizedImg;
        if (images[i].cols > cellWidth || images[i].rows > cellHeight) {
            double scale = min(static_cast<double>(cellWidth) / images[i].cols,
                static_cast<double>(cellHeight) / images[i].rows);
            Size newSize(images[i].cols * scale, images[i].rows * scale);
            resize(images[i], resizedImg, newSize);
        }
        else {
            resizedImg = images[i];
        }

        // 计算放置位置
        int imgX = x + (cellWidth - resizedImg.cols) / 2;
        int imgY = y + titleHeight;

        // 放置图像
        Mat roi = canvas(Rect(imgX, imgY, resizedImg.cols, resizedImg.rows));
        resizedImg.copyTo(roi);

        // 添加标题
        Size textSize = getTextSize(titles[i], fontFace, fontScale, thickness, &baseline);
        int textX = x + (cellWidth - textSize.width) / 2;
        int textY = y + titleHeight / 2 + textSize.height / 2;

        putText(canvas, titles[i], Point(textX, textY),
            fontFace, fontScale, Scalar(0, 0, 0), thickness);

        // 添加尺寸信息
        string info = to_string(images[i].cols) + "x" + to_string(images[i].rows);
        textSize = getTextSize(info, fontFace, fontScale * 0.7, thickness, &baseline);
        textX = x + (cellWidth - textSize.width) / 2;
        textY = imgY + resizedImg.rows + infoHeight;

        putText(canvas, info, Point(textX, textY),
            fontFace, fontScale * 0.7, Scalar(128, 128, 128), thickness);
    }

    imwrite(outputPath, canvas);
    cout << "对比图像已保存: " << outputPath << endl;
}

// 主函数示例
int main(int argc, char* argv[]) {
    cout << "高级图像拼接器 - C++实现" << endl;
    cout << "========================" << endl;

    // 检查命令行参数
    vector<string> imagePaths;
    if (argc >= 3) {
        for (int i = 1; i < argc; ++i) {
            imagePaths.push_back(argv[i]);
        }
    }
    else {
        // 默认使用示例图像
        imagePaths = { "left.png", "right.png" };
    }

    // 检查文件是否存在
    for (const auto& path : imagePaths) {
        ifstream file(path);
        if (!file.good()) {
            cerr << "警告: 文件不存在 - " << path << endl;
        }
    }

    // 读取图像
    vector<Mat> images;
    for (const auto& path : imagePaths) {
        Mat img = imread(path);
        if (img.empty()) {
            cerr << "错误: 无法读取图像 - " << path << endl;
            return -1;
        }
        images.push_back(img);
        cout << "已读取: " << path << " [" << img.cols << "x" << img.rows << "]" << endl;
    }

    if (images.size() < 2) {
        cerr << "错误: 至少需要2张图像" << endl;
        return -1;
    }

    // 配置拼接器
    StitchOptions options;
    options.maxFeatures = 3000;
    options.matchRatio = 0.75f;
    options.ransacThreshold = 5.0f;
    options.pyramidLevels = 5;
    options.verbose = true;

    // 测试不同的融合方法
    vector<string> blendMethods = { "pyramid", "seam", "linear" };
    vector<Mat> results;
    vector<string> resultTitles = { "左图", "右图" };

    for (const auto& method : blendMethods) {
        cout << "\n\n测试融合方法: " << method << endl;
        cout << "--------------------------------" << endl;

        options.blendMethod = method;
        AdvancedImageStitcher stitcher(options);

        try {
            StitchResult result = stitcher.stitchMultiple(images);

            if (result.success) {
                // 保存结果
                string outputPath = "panorama_" + method + ".jpg";
                imwrite(outputPath, result.panorama);
                cout << "全景图已保存: " << outputPath << endl;

                // 添加调试信息
                cout << "\n拼接统计:" << endl;
                result.debugInfo.print();

                // 添加到结果列表
                results.push_back(result.panorama);
                resultTitles.push_back("全景图(" + method + ")");
            }
            else {
                cerr << "拼接失败: " << method << endl;
            }
        }
        catch (const exception& e) {
            cerr << "错误: " << e.what() << endl;
        }
    }

    // 创建对比图像
    if (!results.empty()) {
        vector<Mat> allImages = { images[0], images[1] };
        allImages.insert(allImages.end(), results.begin(), results.end());

        vector<string> allTitles = { "左图", "右图" };
        for (size_t i = 0; i < results.size(); ++i) {
            allTitles.push_back("全景图(" + blendMethods[i] + ")");
        }

        createComparisonImage(allImages, allTitles, "comparison_result.jpg", Size(400, 300));

        cout << "\n处理完成!" << endl;
        cout << "生成的文件:" << endl;
        for (const auto& method : blendMethods) {
            string filename = "panorama_" + method + ".jpg";
            ifstream file(filename);
            if (file.good()) {
                cout << "- " << filename << endl;
            }
        }
        cout << "- comparison_result.jpg" << endl;
    }
    else {
        cerr << "\n所有拼接尝试都失败了!" << endl;
        return -1;
    }

    return 0;
}