# PHÂN TÍCH BIỂU ĐỒ – PRACTICE 3

Trang này trình bày trực tiếp trên GitHub các biểu đồ phân tích kết quả Customer Segmentation, dựa trên số liệu đầu ra của project.

## 1. So sánh Silhouette giữa ba thuật toán

![So sánh Silhouette](figures/silhouette_comparison.svg)

| Thuật toán / cấu hình tốt nhất | Silhouette | Số điểm đánh giá | Noise |
|---|---:|---:|---:|
| DBSCAN (eps=0.5, min_samples=5) | 0.4817 | 140/200 | 60 (30%) |
| K-Means (K=6) | 0.4274 | 200/200 | 0 |
| Agglomerative (Ward, K=5) | 0.3900 | 200/200 | 0 |

**Nhận xét:** DBSCAN có Silhouette cao nhất, nhưng đã loại 30% dữ liệu thành Noise và chỉ tính điểm trên 140 khách hàng còn lại. Vì vậy không thể kết luận DBSCAN tốt hơn tuyệt đối chỉ dựa trên con số Silhouette. Theo logic pipeline hiện tại, K-Means có Silhouette cao nhất trong nhóm K-Means (K=6) được chọn để tạo nhãn cuối.

## 2. Silhouette theo số cụm K của K-Means

![Silhouette theo K](figures/silhouette_by_k.svg)

K=6 đạt 0.4274, cao nhất trong các cấu hình K-Means đã thử (K từ 2 đến 10). Inertia thường giảm khi K tăng, nhưng Silhouette không nhất thiết tăng; vì vậy cần kết hợp chỉ số đánh giá.

## 3. Quy mô sáu cụm khách hàng

![Số lượng khách hàng theo cụm](figures/cluster_sizes.svg)

| Cụm | Số khách hàng | Tuổi trung bình | Thu nhập trung bình (k$) | Spending Score trung bình |
|---:|---:|---:|---:|---:|
| 0 | 38 | 26.68 | 57.58 | 47.79 |
| 1 | 21 | 45.52 | 26.29 | 19.38 |
| 2 | 45 | 56.33 | 54.27 | 49.07 |
| 3 | 33 | 41.94 | 88.94 | 16.97 |
| 4 | 24 | 25.25 | 25.83 | 76.92 |
| 5 | 39 | 32.69 | 86.54 | 82.13 |

## 4. Biểu đồ PCA phân cụm khách hàng

Khi chạy pipeline, biểu đồ PCA được sinh tại:

`outputs/figures/customer_clusters_pca.png`

Biểu đồ thể hiện sáu cụm K-Means sau khi chiếu dữ liệu từ ba chiều xuống hai chiều. PCA chỉ phục vụ trực quan hóa; thuật toán phân cụm vẫn sử dụng ba đặc trưng đã chuẩn hóa.

## 5. EDA – phân phối và quan hệ đặc trưng

Các biểu đồ được sinh tại:

- `outputs/figures/feature_distributions.png` – histogram của Age, Annual Income và Spending Score.
- `outputs/figures/eda_scatterplots.png` – scatterplot giữa các cặp đặc trưng.

## 6. Image Segmentation

Sau khi chạy các lệnh bên dưới, ảnh so sánh sẽ được sinh trong `outputs/segmented_images/`:

```bash
python -m scripts.image_segmentation --k 3
python -m scripts.image_segmentation --k 5
python -m scripts.image_segmentation --k 8
```

Các file `comparison_k3.png`, `comparison_k5.png`, `comparison_k8.png` lần lượt so sánh ảnh gốc và ảnh phân đoạn. Đây là gom cụm pixel theo RGB, không phải nhận diện vật thể.

## 7. Cách chạy lại toàn bộ biểu đồ

```bash
python -m scripts.customer_clustering
python -m scripts.image_segmentation --k 3
python -m scripts.image_segmentation --k 5
python -m scripts.image_segmentation --k 8
```

> Lưu ý: Các biểu đồ SVG trong trang này được lưu trực tiếp trong repository nên GitHub hiển thị ngay. Các biểu đồ PNG do pipeline sinh ra sẽ xuất hiện sau khi chạy script và commit các file output.
