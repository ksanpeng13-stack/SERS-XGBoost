import os
import numpy as np
import pandas as pd
import time
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, \
    classification_report

# ====== 1. 全局字体与路径设置 ======
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['font.weight'] = 'bold'

# 你的数据集路径
train_dir = r"E:\Pycharm_data\Paper1\Major\Dataset\1600_data_train"
train_csv = r"E:\Pycharm_data\Paper1\Major\Dataset\raw_train_labels.csv"
test_dir = r"E:\Pycharm_data\Paper1\Major\Dataset\1600_data_test"
test_csv = r"E:\Pycharm_data\Paper1\Major\Dataset\test_labels.csv"

# 归档路径设计（专门为 SVM 建立独立文件夹，防止数据混乱）
archive_dir = r"E:\Pycharm_data\Paper1\Major\SHAP"
svm_model_dir = r"E:\Pycharm_data\Paper1\Major\Models\Models\SVM\SVM_Fingerprint"
svm_results_dir = r"E:\Pycharm_data\Paper1\Major\Models\Models\SVM\SVM_Fingerprint"

os.makedirs(svm_model_dir, exist_ok=True)
os.makedirs(svm_results_dir, exist_ok=True)

# ====== 2. 加载坐标与截断掩码 (200 - 1800) ======
old_raman_shifts = np.load(os.path.join(archive_dir, 'raman_shifts.npy'))
mask = (old_raman_shifts >= 200.0) & (old_raman_shifts <= 1800.0)
new_raman_shifts = old_raman_shifts[mask]


# ====== 3. 数据读取函数 ======
def load_and_cut_spectrum(file_path, mask):
    data = np.genfromtxt(file_path, skip_header=1, delimiter='\t')
    data = data[~np.isnan(data).any(axis=1)]
    return data[:, 1][mask]


def load_dataset(csv_path, data_dir, mask):
    df = pd.read_csv(csv_path)
    X_list, y_list = [], []
    for _, row in df.iterrows():
        file_path = os.path.join(data_dir, row['filename'])
        if os.path.exists(file_path):
            X_list.append(load_and_cut_spectrum(file_path, mask))
            y_list.append(row['label'])
    return np.array(X_list), np.array(y_list)


print("📂 正在加载并截断【训练集】与【测试集】光谱数据...")
X_train_full, y_train_full = load_dataset(train_csv, train_dir, mask)
X_test, y_test = load_dataset(test_csv, test_dir, mask)

print(f"✅ 训练集形状: {X_train_full.shape} | 测试集形状: {X_test.shape}")

# ====== 4. 构建 SVM 流水线 ======
# Pipeline 保证了每一折数据在训练时独立进行标准化，防止数据穿越
svm_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    # 启用 probability=True 以便后续输出 y_prob 绘制 ROC 图
    ('svm', SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42))
])

# ====== 5. 十折交叉验证 ======
print("\n🚀 开始 SVM 10折交叉验证 (这可能需要一些时间，请耐心等待)...")
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
fold_accs = []
best_acc = 0
best_model_path = os.path.join(svm_model_dir, "best_SVM_fingerprint.pkl")

for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train_full, y_train_full)):
    start_time = time.time()
    X_tr, X_val = X_train_full[tr_idx], X_train_full[val_idx]
    y_tr, y_val = y_train_full[tr_idx], y_train_full[val_idx]

    svm_pipeline.fit(X_tr, y_tr)
    preds = svm_pipeline.predict(X_val)
    acc = accuracy_score(y_val, preds)
    fold_accs.append(acc)

    if acc > best_acc:
        best_acc = acc
        joblib.dump(svm_pipeline, best_model_path)

    print(f"  -- Fold {fold + 1}/10 | Acc: {acc:.4f} | Time: {time.time() - start_time:.2f}s")

print(f"🏆 10折平均准确率: {np.mean(fold_accs):.4f} (+/- {np.std(fold_accs) * 2:.4f})")

# ====== 6. 真实测试集检验与归档 ======
print("\n🚀 正在加载最佳 SVM 模型，并在独立测试集上进行最终检验...")
best_model = joblib.load(best_model_path)

y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)

# 保存底层数据 (给之后画 ROC 和 SHAP 备用)
np.save(os.path.join(svm_results_dir, 'y_prob.npy'), y_prob)
np.save(os.path.join(svm_results_dir, 'y_pred.npy'), y_pred)
np.save(os.path.join(svm_results_dir, 'y_test.npy'), y_test)
np.save(os.path.join(svm_results_dir, 'X_test_cut.npy'), X_test)

print("\n===== ✂️ SVM 指纹区测试集最终报告 =====")
print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred))

# 保存报告
rock_classes = [f"Class {i}" for i in range(8)]
pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).transpose().to_csv(
    os.path.join(svm_results_dir, 'classification_report.csv'))

cm = confusion_matrix(y_test, y_pred)
pd.DataFrame(cm, index=[f"True_{c}" for c in rock_classes], columns=[f"Pred_{c}" for c in rock_classes]).to_csv(
    os.path.join(svm_results_dir, 'confusion_matrix.csv'))

# ====== 7. 绘制高清混淆矩阵 ======
plt.figure(figsize=(12, 10))
cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

ax = sns.heatmap(cm_percent, annot=True, fmt='.2%', cmap='GnBu', square=True,
                 xticklabels=[str(i) for i in range(8)], yticklabels=[str(i) for i in range(8)],
                 annot_kws={"size": 16, "weight": "bold", "family": "Arial"},
                 cbar_kws={"shrink": 0.8, "ticks": []})
ax.collections[0].colorbar.set_ticks([])

label_font = {'family': 'Arial', 'weight': 'bold', 'size': 30}
plt.xlabel("Predicted Label", fontdict=label_font, labelpad=20)
plt.ylabel("True Label", fontdict=label_font, labelpad=20)
plt.xticks(fontsize=25, family='Arial', weight='bold')
plt.yticks(fontsize=25, family='Arial', weight='bold')
plt.title("SVM Confusion Matrix (Fingerprint)", fontsize=36, pad=20)

plt.tight_layout()
cm_plot_path = os.path.join(svm_results_dir, "Confusion_Matrix_SVM_Fingerprint.png")
plt.savefig(cm_plot_path, dpi=600, bbox_inches='tight')
print(f"✅ 高清混淆矩阵已保存至: {cm_plot_path}")

plt.show()