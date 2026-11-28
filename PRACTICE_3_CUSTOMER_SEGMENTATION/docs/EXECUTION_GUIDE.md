# Hướng dẫn chạy Practice 3

    cd PRACTICE_3_CUSTOMER_SEGMENTATION
    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Windows PowerShell: .venv\\Scripts\\Activate.ps1

## Kiểm thử
    pytest -q

## Customer Segmentation
    python scripts/customer_clustering.py

Kết quả: outputs/metrics (data quality, clustering comparison, cluster profiles, summary), outputs/customer_segments.csv và outputs/figures.

## Image Segmentation
    python scripts/image_segmentation.py --k 5
    python scripts/image_segmentation.py --k 3
    python scripts/image_segmentation.py --k 8

Dùng ảnh riêng:
    python scripts/image_segmentation.py --image data/raw/my_image.jpg --k 5 --max-size 256

## Flask
Chạy customer clustering và image segmentation trước, sau đó:
    python app.py

Mở http://127.0.0.1:5000.
