# ITA202 - Assignment - Giai đoạn 2: Tối ưu hóa và Hoàn thiện dự án
# Bài toán: dự đoán bệnh tim (phân loại nhị phân: 0 = không bệnh, 1 = có bệnh)
#
# Nguồn dữ liệu: Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989).
#   Heart Disease [Dataset]. UCI Machine Learning Repository.
#   https://doi.org/10.24432/C52P4X (giấy phép CC BY 4.0)
#
# Các bước: 6. Mô hình nâng cao -> 7. Pipeline -> 8. GridSearchCV + Cross-Validation
#           -> 9. So sánh với mô hình cơ sở (Giai đoạn 1) -> 10. Lưu mô hình .pkl
#
# Chọn mô hình theo F1 trung bình của Cross-Validation trên tập Train, KHÔNG theo tập Test:
# nếu nhìn Test để chọn thì Test không còn là dữ liệu "chưa thấy" và kết quả sẽ bị thổi phồng.
# F1 cân bằng giữa bỏ sót bệnh (Recall) và báo nhầm (Precision).
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # lưu ảnh ra file, không cần mở cửa sổ
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split, validation_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from tien_xu_ly import doc_du_lieu, chuan_bi, tao_pipeline

sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
IMAGE_DIR = BASE_DIR / "hinh"
RESULT_DIR = BASE_DIR / "ket_qua"
MODEL_PATH = BASE_DIR / "mo_hinh_benh_tim.pkl"

RANDOM_STATE = 42
TEST_SIZE = 0.2
SOURCES = {
    "cleveland": "Cleveland (Mỹ)",
    "hungarian": "Hungary",
    "switzerland": "Thụy Sĩ",
    "va": "Long Beach VA (Mỹ)",
}

# 5-fold, giữ tỉ lệ bệnh ở mỗi fold; trộn ngẫu nhiên nhưng cố định để chạy lại ra cùng kết quả
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]
REFIT = "f1"

BASELINE = "LogReg cơ sở (GĐ1)"
# Bộ tham số thử cho từng mô hình; tiền tố "model__" chỉ bước "model" trong Pipeline
MODELS = {
    "Logistic Regression": (
        LogisticRegression(max_iter=1000),
        {"model__C": [0.01, 0.1, 1, 10], "model__class_weight": [None, "balanced"]},
    ),
    "KNN": (
        KNeighborsClassifier(),
        {
            "model__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2],  # 1 = khoảng cách Manhattan, 2 = Euclid
        },
    ),
    "Decision Tree": (
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        {
            "model__max_depth": [2, 3, 4, 5, 6, 8, None],
            "model__min_samples_leaf": [1, 5, 10, 20],
            "model__criterion": ["gini", "entropy"],
        },
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
        {
            "model__n_estimators": [200, 500],
            "model__max_depth": [4, 6, 8, None],
            "model__min_samples_leaf": [1, 3, 5],
            "model__max_features": ["sqrt", 0.5],
        },
    ),
}
COLORS = {
    BASELINE: "#8a8a85",
    "Logistic Regression": "#2a78d6",
    "KNN": "#eb6834",
    "Decision Tree": "#1baf7a",
    "Random Forest": "#eda100",
}
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8a8a85"


def tieu_de(text):
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}")


def luu_hinh(fig, name):
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / name, dpi=150)
    plt.close(fig)
    print("Đã lưu biểu đồ:", f"hinh/{name}")


def chi_so_test(model, X, y):
    pred = model.predict(X)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, model.predict_proba(X)[:, 1]),
    }


def ket_qua_cv(scores, prefix="test_"):
    """Lấy mean/std của từng chỉ số từ kết quả cross_validate hoặc GridSearchCV."""
    return {m: (np.mean(scores[f"{prefix}{m}"]), np.std(scores[f"{prefix}{m}"])) for m in SCORING}


# ---------- 9a. Mô hình cơ sở của Giai đoạn 1, đánh giá lại bằng Cross-Validation ----------
def danh_gia_co_so(X_train, X_test, y_train, y_test):
    pipe = tao_pipeline(LogisticRegression(max_iter=1000))
    scores = cross_validate(pipe, X_train, y_train, cv=CV, scoring=SCORING, n_jobs=-1)
    pipe.fit(X_train, y_train)
    return {
        "pipeline": pipe,
        "params": "mặc định (C=1)",
        "cv": ket_qua_cv(scores),
        "test": chi_so_test(pipe, X_test, y_test),
        "train_accuracy": pipe.score(X_train, y_train),
        "fit_time": 0.0,
    }


# ---------- 6 + 7 + 8. Mô hình nâng cao trong Pipeline, tối ưu bằng GridSearchCV ----------
def toi_uu(name, model, grid, X_train, X_test, y_train, y_test):
    search = GridSearchCV(tao_pipeline(model), grid, cv=CV, scoring=SCORING, refit=REFIT, n_jobs=-1)
    start = time.perf_counter()
    search.fit(X_train, y_train)
    elapsed = time.perf_counter() - start
    best = search.best_index_
    cv_results = {m: (search.cv_results_[f"mean_test_{m}"][best], search.cv_results_[f"std_test_{m}"][best]) for m in SCORING}
    params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    n = len(search.cv_results_["params"])
    print(f"{name:<20} thử {n:>3} bộ tham số x 5 fold = {n * 5:>3} lần huấn luyện ({elapsed:.1f} giây)")
    print(f"{'':<20} tốt nhất: {params}")
    print(f"{'':<20} F1 (CV) = {cv_results['f1'][0]:.4f} ± {cv_results['f1'][1]:.4f}")
    return {
        "pipeline": search.best_estimator_,
        "params": params,
        "cv": cv_results,
        "test": chi_so_test(search.best_estimator_, X_test, y_test),
        "train_accuracy": search.best_estimator_.score(X_train, y_train),
        "fit_time": elapsed,
    }


def bang_so_sanh(results):
    rows = []
    for name, r in results.items():
        row = {"Mô hình": name}
        for m in SCORING:
            row[f"CV {m}"] = r["cv"][m][0]
            row[f"CV {m} std"] = r["cv"][m][1]
        row["Train accuracy"] = r["train_accuracy"]
        for m in SCORING:
            row[f"Test {m}"] = r["test"][m]
        row["Tham số tốt nhất"] = str(r["params"])
        rows.append(row)
    return pd.DataFrame(rows).set_index("Mô hình")


# ---------- Biểu đồ ----------
def ve_so_sanh(table, best):
    # Dạng điểm + thanh sai số (không dùng cột) vì trục không bắt đầu từ 0
    order = table.sort_values("CV f1").index
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.errorbar(
        table.loc[order, "CV f1"], y, xerr=table.loc[order, "CV f1 std"], fmt="o", color=BLUE, markersize=8,
        ecolor=BLUE, elinewidth=2, capsize=4, label="F1 trung bình 5-fold CV (± độ lệch chuẩn)",
    )
    ax.scatter(table.loc[order, "Test f1"], y, marker="D", s=55, color=ORANGE, zorder=3, label="F1 trên tập Test")
    for i, name in enumerate(order):
        ax.text(0.905, i, f"CV {table.loc[name, 'CV f1']:.3f} | Test {table.loc[name, 'Test f1']:.3f}", va="center", fontsize=9)
    ax.set_yticks(y, [f"{n}  (được chọn)" if n == best else n for n in order])
    ax.set(xlim=(0.74, 1.0), ylim=(-0.6, len(order) - 0.4), xlabel="F1", title="So sánh mô hình (chọn theo F1 của Cross-Validation)")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=9)
    luu_hinh(fig, "01_so_sanh_mo_hinh.png")


def ve_roc(results, X_test, y_test):
    fig, ax = plt.subplots(figsize=(6, 5.2))
    for name, r in results.items():
        RocCurveDisplay.from_estimator(
            r["pipeline"], X_test, y_test, name=name, ax=ax,
            curve_kwargs={"color": COLORS[name], "linewidth": 2, "linestyle": "--" if name == BASELINE else "-"},
        )
    ax.plot([0, 1], [0, 1], color=GRAY, linestyle=":", linewidth=1, label="Đoán ngẫu nhiên")
    ax.set(title="Đường ROC trên tập Test", xlabel="Tỉ lệ báo nhầm (FPR)", ylabel="Tỉ lệ phát hiện (Recall)")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    luu_hinh(fig, "02_roc.png")


def ve_confusion(best_name, pipe, base_pipe, X_test, y_test):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, (name, model) in zip(axes, [(BASELINE, base_pipe), (best_name, pipe)]):
        ConfusionMatrixDisplay.from_estimator(
            model, X_test, y_test, display_labels=["Không bệnh", "Có bệnh"], cmap="Blues", colorbar=False, ax=ax
        )
        ax.set(title=name, xlabel="Dự đoán", ylabel="Thực tế")
    fig.suptitle("Ma trận nhầm lẫn trên tập Test")
    luu_hinh(fig, "03_confusion_matrix.png")


def ve_overfitting(X_train, y_train):
    # Chỉ thay max_depth, các tham số khác để mặc định (min_samples_leaf=1) để thấy rõ overfitting:
    # cây càng sâu thì điểm Train càng tăng còn điểm CV giảm -> khoảng cách lớn dần là dấu hiệu học thuộc
    depths = list(range(1, 16))
    train, valid = validation_curve(
        tao_pipeline(DecisionTreeClassifier(random_state=RANDOM_STATE)), X_train, y_train,
        param_name="model__max_depth", param_range=depths, cv=CV, scoring=REFIT, n_jobs=-1,
    )
    best_depth = depths[int(np.argmax(valid.mean(axis=1)))]
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    for scores, color, label in [(train, BLUE, "Train"), (valid, ORANGE, "Cross-Validation")]:
        ax.plot(depths, scores.mean(axis=1), "o-", color=color, linewidth=2, markersize=5, label=label)
        ax.fill_between(depths, scores.mean(axis=1) - scores.std(axis=1), scores.mean(axis=1) + scores.std(axis=1), color=color, alpha=0.15)
    ax.axvline(best_depth, color=GRAY, linestyle="--", linewidth=1)
    ax.text(best_depth + 0.2, 0.62, f"CV tốt nhất: max_depth = {best_depth}", color="#52514e")
    ax.annotate("khoảng cách Train - CV\nlớn dần = overfitting", xy=(12, 0.86), ha="center", color="#52514e")
    ax.set(xlabel="max_depth", ylabel="F1", ylim=(0.6, 1.02), title="Decision Tree: ảnh hưởng của độ sâu cây")
    ax.legend(loc="lower right", frameon=False)
    luu_hinh(fig, "04_overfitting_decision_tree.png")
    return depths, train.mean(axis=1), valid.mean(axis=1)


def ve_tam_quan_trong(pipe, X_test, y_test):
    # Permutation importance: xáo trộn một cột của tập Test, F1 giảm càng nhiều thì cột càng quan trọng.
    # Tính trên 11 cột gốc vì Pipeline nhận dữ liệu thô.
    result = permutation_importance(pipe, X_test, y_test, scoring="f1", n_repeats=30, random_state=RANDOM_STATE, n_jobs=-1)
    imp = pd.DataFrame({"mean": result.importances_mean, "std": result.importances_std}, index=X_test.columns).sort_values("mean")
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.barh(imp.index, imp["mean"], xerr=imp["std"], height=0.6, color=[BLUE if v > 0 else "#9ec5f4" for v in imp["mean"]],
            error_kw={"ecolor": "#52514e", "capsize": 2})
    ax.axvline(0, color=GRAY, linewidth=1)
    ax.set(title="Mức độ quan trọng của đặc trưng (Permutation Importance)", xlabel="F1 giảm khi xáo trộn cột")
    luu_hinh(fig, "05_tam_quan_trong.png")
    return imp.sort_values("mean", ascending=False)


def main():
    IMAGE_DIR.mkdir(exist_ok=True)
    RESULT_DIR.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})

    tieu_de("CHUẨN BỊ DỮ LIỆU (giống Giai đoạn 1)")
    X, y = chuan_bi(doc_du_lieu(DATA_DIR, SOURCES))
    # Cùng test_size, random_state, stratify với Giai đoạn 1 -> cùng 184 bệnh nhân trong tập Test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    print("Sau khi xóa trùng:", X.shape, "| Train:", X_train.shape, "| Test:", X_test.shape)
    print(f"Tỉ lệ có bệnh: Train {y_train.mean():.1%} | Test {y_test.mean():.1%}")
    print("Pipeline gồm:", [name for name, _ in tao_pipeline(None).steps])

    tieu_de("6-8. MÔ HÌNH NÂNG CAO + PIPELINE + GRIDSEARCHCV (5-fold, chọn theo F1)")
    results = {BASELINE: danh_gia_co_so(X_train, X_test, y_train, y_test)}
    base_cv = results[BASELINE]["cv"]["f1"]
    print(f"{BASELINE:<20} F1 (CV) = {base_cv[0]:.4f} ± {base_cv[1]:.4f}")
    for name, (model, grid) in MODELS.items():
        results[name] = toi_uu(name, model, grid, X_train, X_test, y_train, y_test)

    tieu_de("9. SO SÁNH VỚI MÔ HÌNH CƠ SỞ")
    table = bang_so_sanh(results)
    tuned = table.drop(index=BASELINE)
    best_name = tuned["CV f1"].idxmax()
    moc = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    print(f"(Mốc so sánh - luôn đoán 'có bệnh': Test accuracy {moc.score(X_test, y_test):.4f})\n")
    print("Cross-Validation trên Train (mean ± std):")
    cv_view = pd.DataFrame({m: [f"{table.loc[n, f'CV {m}']:.4f} ± {table.loc[n, f'CV {m} std']:.4f}" for n in table.index] for m in SCORING}, index=table.index)
    print(cv_view.to_string())
    print("\nTập Test (184 bệnh nhân):")
    print(table[["Train accuracy"] + [f"Test {m}" for m in SCORING]].round(4).to_string())

    best = results[best_name]
    base = results[BASELINE]
    print(f"\n=> Mô hình được chọn (F1 CV cao nhất): {best_name}")
    print(f"   Tham số: {best['params']}")
    for m in SCORING:
        diff = best["test"][m] - base["test"][m]
        print(f"   Test {m:<9}: {base['test'][m]:.4f} -> {best['test'][m]:.4f} ({diff:+.4f})")
    print(f"   Chênh lệch Train - Test accuracy: {best['train_accuracy'] - best['test']['accuracy']:+.4f}")

    print(f"\n--- Classification report của {best_name} (Test) ---")
    pred = best["pipeline"].predict(X_test)
    print(classification_report(y_test, pred, target_names=["Không bệnh", "Có bệnh"], digits=4))
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    btn, bfp, bfn, btp = confusion_matrix(y_test, base["pipeline"].predict(X_test)).ravel()
    print(f"Confusion Matrix: TN = {tn}, FP = {fp}, FN = {fn}, TP = {tp}  (cơ sở: TN = {btn}, FP = {bfp}, FN = {bfn}, TP = {btp})")

    tieu_de("BIỂU ĐỒ VÀ PHÂN TÍCH")
    ve_so_sanh(table, best_name)
    ve_roc(results, X_test, y_test)
    ve_confusion(best_name, best["pipeline"], base["pipeline"], X_test, y_test)
    depths, train_acc, valid_acc = ve_overfitting(X_train, y_train)
    print("Decision Tree theo max_depth (F1 Train / CV):")
    for d, tr, va in zip(depths, train_acc, valid_acc):
        print(f"  depth {d:>2}: {tr:.4f} / {va:.4f}")
    importance = ve_tam_quan_trong(best["pipeline"], X_test, y_test)
    print(f"Permutation importance của {best_name} (F1 giảm trung bình):")
    print(importance.round(4).to_string())

    tieu_de("10. ĐÓNG GÓI MÔ HÌNH")
    joblib.dump(best["pipeline"], MODEL_PATH)
    loaded = joblib.load(MODEL_PATH)
    same = (loaded.predict(X_test) == pred).all()
    print(f"Đã lưu: {MODEL_PATH.name} ({MODEL_PATH.stat().st_size / 1024:.0f} KB)")
    print("Nạp lại và dự đoán tập Test cho kết quả giống hệt:", bool(same))

    table.round(6).to_csv(RESULT_DIR / "so_sanh_mo_hinh.csv", encoding="utf-8-sig")
    info = {
        "mo_hinh": best_name,
        "tham_so": best["params"],
        "chon_theo": f"{REFIT} trung bình 5-fold CV trên tập Train",
        "dac_trung_dau_vao": X.columns.tolist(),
        "nhan": {"0": "không bệnh", "1": "có bệnh"},
        "test": {m: round(v, 4) for m, v in best["test"].items()},
        "co_so_giai_doan_1_test": {m: round(v, 4) for m, v in base["test"].items()},
        "scikit_learn": sklearn.__version__,
    }
    (RESULT_DIR / "thong_tin_mo_hinh.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Đã lưu: ket_qua/so_sanh_mo_hinh.csv, ket_qua/thong_tin_mo_hinh.json")


if __name__ == "__main__":
    main()
