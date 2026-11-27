# Mô tả Practice 3 – From Scratch

Bài thực hành có hai phần: (1) phân nhóm khách hàng theo Age, Annual Income và Spending Score; (2) phân đoạn ảnh theo màu RGB bằng K-Means.

Customer Segmentation gồm EDA, kiểm tra missing/outlier bằng IQR, tự chuẩn hóa ba feature, thử K-Means, DBSCAN và Agglomerative (Ward), đánh giá bằng Silhouette tự tính và trực quan hóa bằng PCA tự viết. Gender chỉ dùng mô tả cluster, không dùng làm feature.

Image Segmentation đọc ảnh RGB bằng Pillow, resize, flatten thành vectors RGB, tự train K-Means, thay pixel bằng centroid và reshape lại để so sánh ảnh gốc/kết quả. Nếu không có ảnh đầu vào, tạo ảnh phong cảnh demo bằng NumPy.

Các phần tự triển khai: K-Means++/Lloyd, DBSCAN density expansion, Agglomerative Ward, Standardization, PCA covariance/eigendecomposition và Silhouette. Các thư viện hỗ trợ: NumPy, Pandas, Matplotlib, Pillow, Flask, pytest. Không dùng Scikit-learn hoặc scikit-image.
