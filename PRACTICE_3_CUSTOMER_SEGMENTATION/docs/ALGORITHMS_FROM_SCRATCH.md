# Practice 3 – Algorithms from Scratch

Toàn bộ thuật toán clustering, preprocessing và metric được tự cài đặt bằng Python + NumPy. Không dùng Scikit-learn để train, predict, chuẩn hóa, PCA hoặc đánh giá.

## K-Means
- Purpose: chia dữ liệu thành K cụm dựa trên centroid gần nhất.
- Input: ma trận X (samples x features), số cụm K.
- Output: cluster labels, centroids và inertia.
- Training: khởi tạo K-Means++; tính Euclidean distance; gán điểm vào centroid gần nhất; cập nhật centroid bằng mean; lặp đến khi hội tụ hoặc đạt max_iter; lặp n_init lần và giữ inertia thấp nhất.
- Objective: tổng bình phương khoảng cách từ mỗi điểm đến centroid của cụm.
- Inference: predict điểm mới bằng cách chọn centroid gần nhất.

## DBSCAN
- Purpose: phát hiện cụm theo mật độ và xác định noise.
- Input: X, eps và min_samples (tính cả điểm đang xét).
- Output: cluster labels; -1 biểu thị noise.
- Training: tạo epsilon-neighborhood; tìm core points; mở rộng cụm qua density-reachable points.
- Inference: không có centroid cố định hay predict chuẩn; chạy fit_predict trên tập dữ liệu cần phân cụm.

## Agglomerative (Ward)
- Purpose: phân cụm phân cấp từ dưới lên.
- Input: X và số cụm cuối.
- Output: labels và các cặp cluster được merge.
- Training: bắt đầu mỗi điểm là một cụm; merge cặp có mức tăng within-cluster sum of squares nhỏ nhất; dừng khi còn K cụm.
- Ward merge cost = |A||B|/(|A|+|B|) * ||mean(A)-mean(B)||².
- Inference: không có predict chuẩn cho sample mới; dùng fit_predict.

## Standardization
Fit mean μ và population standard deviation σ cho từng feature. Transform z=(x-μ)/σ. Nếu σ=0, thay bằng 1. Dùng lại mean/scale đã fit cho dữ liệu mới.

## PCA
Trừ mean, tính covariance matrix, tìm eigenvalues/eigenvectors bằng symmetric eigendecomposition, sắp xếp eigenvalues giảm dần và project dữ liệu lên principal components. PCA chỉ phục vụ biểu đồ 2D; clustering vẫn dùng ba feature gốc đã chuẩn hóa.

## Silhouette Coefficient
a(i) là khoảng cách trung bình từ điểm i đến các điểm khác cùng cụm. b(i) là khoảng cách trung bình nhỏ nhất từ i đến một cụm khác. s(i)=(b(i)-a(i))/max(a(i),b(i)). Score tổng thể là mean của sample scores; singleton có score 0. DBSCAN noise (-1) bị loại khỏi score và được báo cáo riêng.

## Practice mapping
Customer segmentation: Age, Annual Income và Spending Score -> Standardization -> K-Means/DBSCAN/Agglomerative -> Silhouette -> PCA visualization.
Image segmentation: RGB image -> resize -> reshape pixels thành (n_pixels, 3) -> K-Means -> replace pixel bằng centroid -> reshape về kích thước ảnh.
