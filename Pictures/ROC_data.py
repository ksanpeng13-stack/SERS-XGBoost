import os
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, \
    classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# ====== 路径 ======
test_dir = r"E:\Pycharm_data\Paper1\Major\Dataset\1600_data_test"
csv_path = r"E:\Pycharm_data\Paper1\Major\Dataset\test_labels.csv"
model_path = r"E:\Pycharm_data\Paper1\Major\Models\XGBoost\best_XGBoost.pkl"

# 【新增】结果归档保存路径
results_dir = r"E:\Pycharm_data\Paper1\Major\Results_Archive"
os.makedirs(results_dir, exist_ok=True)
print(f"📁 结果将自动保存至: {results_dir}")

# ====== 加载模型 ======
model = joblib.load(model_path)
print("✅ 模型加载成功")

# ====== 读取CSV ======
df = pd.read_csv(csv_path)

X_test = []
y_test = []

# ====== 光谱读取函数 ======
def load_spectrum(file_path):
    data = np.genfromtxt(file_path, skip_header=1, delimiter='\t')
    data = data[~np.isnan(data).any(axis=1)]
    return data[:, 1]  # intensity

# ====== 加载测试数据 ======
for _, row in df.iterrows():
    file = row['filename']
    label = row['label']

    file_path = os.path.join(test_dir, file)

    if not os.path.exists(file_path):
        print(f"⚠️ 文件缺失: {file}")
        continue

    spectrum = load_spectrum(file_path)

    X_test.append(spectrum)
    y_test.append(label)

X_test = np.array(X_test)
y_test = np.array(y_test)

print("Test数据形状:", X_test.shape)

# ====== 预测 ======
y_pred = model.predict(X_test)

# 【新增】获取软预测概率 (画ROC曲线的绝对刚需)
y_prob = model.predict_proba(X_test)

# 【新增】一键保存所有底层核心数据
np.save(os.path.join(results_dir, 'y_prob.npy'), y_prob)
np.save(os.path.join(results_dir, 'y_pred.npy'), y_pred)
np.save(os.path.join(results_dir, 'y_test.npy'), y_test)
np.save(os.path.join(results_dir, 'X_test.npy'), X_test) # 为后续SHAP特征归因分析备用
print("✅ .npy 核心矩阵数据已保存")

# ====== 指标 ======
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='macro')
recall = recall_score(y_test, y_pred, average='macro')
f1 = f1_score(y_test, y_pred, average='macro')

print("\n===== 测试集最终结果 =====")
print(f"Accuracy : {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}")

print("\n===== 分类报告 =====")
report_str = classification_report(y_test, y_pred)
print(report_str)

# 【新增】保存分类报告为 CSV，方便直接粘到论文表格里
rock_classes = [f"class{i}" for i in range(8)]
report_dict = classification_report(y_test, y_pred, output_dict=True)
pd.DataFrame(report_dict).transpose().to_csv(os.path.join(results_dir, 'classification_report.csv'))

# ====== 混淆矩阵 ======
cm = confusion_matrix(y_test, y_pred)

# 【新增】保存混淆矩阵原始数据
pd.DataFrame(cm, index=[f"True_{c}" for c in rock_classes],
             columns=[f"Pred_{c}" for c in rock_classes]).to_csv(os.path.join(results_dir, 'confusion_matrix.csv'))

# 绘图
plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=rock_classes,
    yticklabels=rock_classes
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix (Test Set)")
plt.tight_layout()

# 【新增】保存高清混淆矩阵图表
cm_plot_path = os.path.join(results_dir, "confusion_matrix_plot.png")
plt.savefig(cm_plot_path, dpi=300, bbox_inches='tight') # 300 dpi 满足多数学术期刊要求
print(f"✅ 混淆矩阵图表已保存至: {cm_plot_path}")

plt.show()