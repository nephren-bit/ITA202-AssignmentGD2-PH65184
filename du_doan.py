# Dùng thử mô hình đã đóng gói: nạp file .pkl và dự đoán cho bệnh nhân mới.
# Chạy sau giai_doan2.py. Không cần huấn luyện lại, không cần tự tiền xử lý:
# Pipeline trong file .pkl tự sửa số 0 vô lý, điền giá trị thiếu, mã hóa và chuẩn hóa.
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import tien_xu_ly  # noqa: F401 - joblib cần import được các lớp tiền xử lý tự viết để nạp Pipeline

sys.stdout.reconfigure(encoding="utf-8")

MODEL_PATH = Path(__file__).resolve().parent / "mo_hinh_benh_tim.pkl"

# Dữ liệu nhập theo đúng 11 cột đầu vào; NaN = chưa đo được
BENH_NHAN = pd.DataFrame(
    [
        # Nam 63 tuổi, đau ngực không triệu chứng (cp=4), đau khi gắng sức, ST chênh 2.5
        {"age": 63, "trestbps": 150, "chol": 280, "thalach": 115, "oldpeak": 2.5, "sex": 1, "fbs": 0, "exang": 1, "cp": 4, "restecg": 2, "slope": 2},
        # Nữ 45 tuổi, đau ngực loại 2, nhịp tim tối đa cao, không đau khi gắng sức
        {"age": 45, "trestbps": 120, "chol": 210, "thalach": 170, "oldpeak": 0.0, "sex": 0, "fbs": 0, "exang": 0, "cp": 2, "restecg": 0, "slope": 1},
        # Hồ sơ thiếu: cholesterol ghi 0 (chưa đo), không có slope
        {"age": 55, "trestbps": 135, "chol": 0, "thalach": 140, "oldpeak": 1.0, "sex": 1, "fbs": 0, "exang": 0, "cp": 3, "restecg": 0, "slope": np.nan},
    ]
)


if __name__ == "__main__":
    model = joblib.load(MODEL_PATH)
    print("Đã nạp:", MODEL_PATH.name, "| Mô hình:", type(model.named_steps["model"]).__name__)

    proba = model.predict_proba(BENH_NHAN)[:, 1]
    pred = model.predict(BENH_NHAN)
    print()
    for i, (p, label) in enumerate(zip(proba, pred), start=1):
        ket_luan = "CÓ nguy cơ bệnh tim" if label == 1 else "không có dấu hiệu bệnh tim"
        print(f"Bệnh nhân {i}: xác suất có bệnh = {p:.1%} -> {ket_luan}")
    print("\nLưu ý: mô hình chỉ phục vụ học tập, không thay thế chẩn đoán của bác sĩ.")
