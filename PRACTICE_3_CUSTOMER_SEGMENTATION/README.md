# Bài thực hành 3 – Customer Segmentation và Image Segmentation (From Scratch)

Practice 3 gồm Customer Segmentation và K-Means Image Segmentation. K-Means, DBSCAN, Agglomerative, Standardization, Silhouette và PCA được tự triển khai bằng Python + NumPy. Không dùng Scikit-learn để train, predict, preprocess hoặc evaluate.

## Thành phần
- algorithms/: KMeans, DBSCAN, AgglomerativeClustering.
- preprocessing/: StandardScaler và PCA tự viết.
- evaluation/: silhouette_samples và silhouette_score tự viết.
- scripts/: pipeline phân nhóm khách hàng và phân đoạn ảnh.
- data/raw/: Mall_Customers.csv.

## Cài đặt và chạy
    pip install -r requirements.txt
    pytest -q
    python scripts/customer_clustering.py
    python scripts/image_segmentation.py --k 5
    python app.py

Nếu không truyền đường dẫn ảnh, chương trình sinh ảnh phong cảnh demo bằng NumPy. Dùng ảnh riêng bằng:
    python scripts/image_segmentation.py --image data/raw/my_image.jpg --k 5

## Ghi chú
- K-Means có fit/predict/fit_predict.
- DBSCAN và Agglomerative không có centroid-based predict chuẩn; dùng fit_predict trên tập dữ liệu cần phân cụm.
- DBSCAN noise được gán label -1, bỏ khỏi Silhouette và báo cáo riêng.
- PCA chỉ dùng trực quan hóa 2D; phân cụm dùng đủ ba feature đã chuẩn hóa.
- Phân đoạn ảnh gom pixel theo RGB, không nhận diện ngữ nghĩa vật thể.
- Xem docs/ALGORITHMS_FROM_SCRATCH.md để biết Purpose, Input, Output, Training và Inference của từng thuật toán.

Thư viện: NumPy, Pandas, Matplotlib, Pillow, Flask, pytest. Không phụ thuộc Scikit-learn hoặc scikit-image.

## Biểu đồ và phân tích kết quả

Xem [PHÂN TÍCH BIỂU ĐỒ](docs/PHAN_TICH_BIEU_DO.md) để xem trực tiếp trên GitHub các biểu đồ Silhouette, so sánh thuật toán, quy mô cụm và hướng dẫn đọc kết quả.
