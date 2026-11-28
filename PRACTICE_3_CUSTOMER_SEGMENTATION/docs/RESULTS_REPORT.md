# Báo cáo kết quả thực nghiệm – Practice 3 (From Scratch)

## 1. Phạm vi phiên bản

Phiên bản này thay thế các lời gọi Scikit-learn bằng các cài đặt riêng trong algorithms, preprocessing và evaluation. Các số liệu trong báo cáo cũ thuộc lần chạy trước, không phải kết quả xác nhận của phiên bản from-scratch.

## 2. Chạy lại thực nghiệm

    pytest -q
    python scripts/customer_clustering.py
    python scripts/image_segmentation.py --k 3
    python scripts/image_segmentation.py --k 5
    python scripts/image_segmentation.py --k 8

## 3. Kết quả cần ghi nhận

Customer segmentation:
- Số bản ghi hợp lệ và best K-Means: outputs/metrics/run_summary.json
- So sánh K-Means, DBSCAN và Agglomerative: outputs/metrics/clustering_comparison.csv
- Đặc điểm từng customer segment: outputs/metrics/cluster_profiles.csv
- Chất lượng dữ liệu: outputs/metrics/data_quality.csv
- Phân bố Gender theo cluster: outputs/metrics/gender_distribution_by_cluster.csv
- Biểu đồ: outputs/figures/

Image segmentation:
- Ảnh kết quả: outputs/segmented_images/segmented_kK.png
- Ảnh so sánh: outputs/segmented_images/comparison_kK.png

## 4. Cách diễn giải

Silhouette gần 1 thường biểu thị cụm tách biệt tốt; gần 0 biểu thị cụm có thể chồng lấn; âm có thể biểu thị điểm được gán chưa phù hợp. DBSCAN loại noise (label -1) khỏi Silhouette và báo cáo riêng số lượng/tỷ lệ noise. Vì vậy cần xem Silhouette cùng noise_ratio.

PCA chỉ chiếu dữ liệu xuống hai chiều để trực quan hóa; clustering vẫn sử dụng đủ ba feature đã chuẩn hóa. Với image segmentation, K nhỏ thường tạo ảnh ít màu đại diện hơn, K lớn giữ lại nhiều sắc thái hơn.

## 5. Ghi kết quả thực tế

Cập nhật bảng sau khi chạy trên môi trường của bạn. Không điền số liệu ước đoán.

| Nội dung | Kết quả thực tế |
|---|---|
| Pytest | Chưa chạy trên phiên bản from-scratch |
| Số customer hợp lệ | Lấy từ run_summary.json |
| K-Means best K | Lấy từ run_summary.json |
| K-Means Silhouette | Lấy từ run_summary.json |
| Best overall algorithm | Lấy từ run_summary.json |
| Best overall Silhouette | Lấy từ run_summary.json |
| DBSCAN noise ratio | Lấy từ clustering_comparison.csv |
