# Các bước tiền xử lý dùng chung cho huấn luyện (giai_doan2.py) và dự đoán (du_doan.py).
#
# Tách ra file riêng vì joblib chỉ lưu TÊN lớp vào file .pkl: khi nạp mô hình,
# Python phải import được đúng module này thì mới dựng lại được Pipeline.
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

COLUMNS = [
    "age",  # tuổi
    "sex",  # giới tính: 1 = nam, 0 = nữ
    "cp",  # loại đau ngực: 1-4 (4 = không triệu chứng)
    "trestbps",  # huyết áp lúc nghỉ (mm Hg)
    "chol",  # cholesterol (mg/dl)
    "fbs",  # đường huyết lúc đói > 120 mg/dl
    "restecg",  # điện tâm đồ lúc nghỉ: 0-2
    "thalach",  # nhịp tim tối đa
    "exang",  # đau ngực khi gắng sức
    "oldpeak",  # độ chênh ST khi gắng sức so với lúc nghỉ
    "slope",  # độ dốc đoạn ST: 1-3
    "ca",  # số mạch máu chính nhìn thấy qua chụp huỳnh quang: 0-3
    "thal",  # kết quả xạ hình thallium: 3, 6, 7
    "num",  # chẩn đoán gốc: 0 = không bệnh, 1-4 = có bệnh
]
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
BINARY = ["sex", "fbs", "exang"]
CATEGORIES = {"cp": [1, 2, 3, 4], "restecg": [0, 1, 2], "slope": [1, 2, 3]}
FEATURES = NUMERIC + BINARY + list(CATEGORIES)  # 11 cột đầu vào của mô hình

ZERO_IS_MISSING = ["trestbps", "chol"]  # huyết áp và cholesterol không thể bằng 0
# ca (66%) và thal (53%) thiếu quá 50% trên dữ liệu gốc nên bị loại (giống Giai đoạn 1)
DROP_COLUMNS = ["ca", "thal"]


class ZeroToNaN(BaseEstimator, TransformerMixin):
    """Đổi các số 0 vô lý thành NaN để bước điền giá trị thiếu xử lý."""

    def __init__(self, columns=ZERO_IS_MISSING):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.columns:
            X[col] = X[col].mask(X[col] == 0)
        return X


class IQRClipper(BaseEstimator, TransformerMixin):
    """Kéo ngoại lệ về ngưỡng [Q1 - k*IQR, Q3 + k*IQR]; ngưỡng chỉ học từ dữ liệu lúc fit."""

    def __init__(self, k=1.5):
        self.k = k

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
        self.lower_ = q1 - self.k * (q3 - q1)
        self.upper_ = q3 + self.k * (q3 - q1)
        return self

    def transform(self, X):
        # np.clip giữ nguyên NaN, để bước SimpleImputer phía sau điền
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)


def tao_tien_xu_ly():
    """Toàn bộ tiền xử lý của Giai đoạn 1, đóng gói thành các bước của Pipeline."""
    columns = ColumnTransformer(
        [
            ("so", Pipeline([("ngoai_le", IQRClipper()), ("dien", SimpleImputer(strategy="median"))]), NUMERIC),
            ("nhi_phan", SimpleImputer(strategy="most_frequent"), BINARY),
            (
                "phan_loai",
                Pipeline(
                    [
                        ("dien", SimpleImputer(strategy="most_frequent")),
                        ("one_hot", OneHotEncoder(categories=list(CATEGORIES.values()), drop="first")),
                    ]
                ),
                list(CATEGORIES),
            ),
        ],
        sparse_threshold=0,
    )
    return [("so_0_thanh_nan", ZeroToNaN()), ("cot", columns), ("chuan_hoa", StandardScaler())]


def tao_pipeline(model):
    return Pipeline(tao_tien_xu_ly() + [("model", model)])


def doc_du_lieu(data_dir, sources):
    frames = []
    for key, name in sources.items():
        # File gốc không có dòng tiêu đề, giá trị thiếu ghi bằng dấu "?"
        part = pd.read_csv(data_dir / f"processed.{key}.data", header=None, names=COLUMNS, na_values="?")
        part["source"] = name
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


def chuan_bi(raw):
    """Các bước không học từ dữ liệu: xóa trùng, tạo nhãn, chọn cột. Trả về (X, y)."""
    df = raw.drop_duplicates().reset_index(drop=True)
    y = (df["num"] > 0).astype(int).rename("target")
    return df[FEATURES], y
