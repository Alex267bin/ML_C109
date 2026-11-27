# Báo cáo kết quả thực nghiệm – Practice 3 (From Scratch)

## 1. Phạm vi phiên bản

Phiên bản này thay thế các lời gọi Scikit-learn bằng những cài đặt riêng trong thư mục algorithms, preprocessing và evaluation. Các số liệu được lưu trong báo cáo cũ thuộc lần chạy trước và không được xem là kết quả xác nhận của phiên bản from-scratch.

## 2. Cách tạo kết quả thực nghiệm mới

Chạy:

    pytest -q
    python scripts/customer_clustering.py
    python scripts/image_segmentation.py --k 3
    python scripts/image_segmentation.py --k 5
    python scripts/image_segmentation.py --k 8

## 3. Các kết quả cần ghi nhận

Customer segmentation:
- Số bản ghi hợp lệ: outputs/metrics/run_summary.json
- Cấu hình K-Means tốt nhất và Silhouette: outputs/metrics/run_summary.json
- So sánh K-Means, DBSCAN và Agglomerative: outputs/metrics/clustering_comparison.csv
- Đặc điểm trung bình của từng customer segment: outputs/metrics/cluster_profiles.csv
- Chất lượng dữ liệu: outputs/metrics/data_quality.csv
- Phân bố Gender theo cluster (chỉ mô tả, không dùng làm feature): outputs/metrics/gender_distribution_by_cluster.csv
- PCA visualization và EDA charts: outputs/figures/

Image segmentation:
- Ảnh kết quả: outputs/segmented_images/segmented_kK.png
- Ảnh so sánh: outputs/segmented_images/comparison_kK.png

## 4. Cách diễn giải

Silhouette gần 1 thường biểu thị cụm tách biệt tốt; gần 0 biểu thị các cụm có thể chồng lấn; âm có thể biểu thị điểm được gán chưa phù hợp. DBSCAN loại noise (label -1) khỏi Silhouette và báo cáo riêng số lượng/tỷ lệ noise. Vì vậy cần đọc Silhouette cùng noise_ratio, không so sánh riêng điểm số.

PCA chỉ dùng để chiếu dữ liệu xuống hai chiều cho biểu đồ. Cả ba feature đã chuẩn hóa vẫn được dùng trong clustering. Với image segmentation, K nhỏ thường tạo ảnh ít màu đại diện hơn; K lớn giữ lại nhiều sắc thái màu hơn.

## 5. Ghi kết quả thực tế

Sau khi chạy trên máy của bạn, hãy cập nhật bảng dưới đây bằng số liệu lấy trực tiếp từ các file output. Không điền số liệu ước đoán.

| Nội dung | Kết quả thực tế |
|---|---|
| Pytest | Chưa chạy trên phiên bản from-scratch |
| Số customer hợp lệ | Lấy từ run_summary.json |
| K-Means best K | Lấy từ run_summary.json |
| K-Means Silhouette | Lấy từ run_summary.json |
| Best overall algorithm | Lấy từ run_summary.json |
| Best overall Silhouette | Lấy từ run_summary.json |
| DBSCAN noise ratio | Lấy từ clustering_comparison.csv |
