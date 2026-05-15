import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

# ====== 1. 全局字体与字重设置 ======
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'

# ====== 2. 加载数据 ======
results_dir = r"E:\Pycharm_data\Paper1\Major\Results_Archive"
y_test = np.load(os.path.join(results_dir, 'y_test.npy'))
y_prob = np.load(os.path.join(results_dir, 'y_prob.npy'))

rock_classes = ['Class 0', 'Class 1', 'Class 2', 'Class 3', 'Class 4', 'Class 5', 'Class 6', 'Class 7']
n_classes = len(rock_classes)

# ====== 3. 数据预处理与计算 ======
y_test_bin = label_binarize(y_test, classes=range(n_classes))
fpr = dict(); tpr = dict(); roc_auc = dict()

for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

fpr["micro"], tpr["micro"], _ = roc_curve(y_test_bin.ravel(), y_prob.ravel())
roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
mean_tpr = np.zeros_like(all_fpr)
for i in range(n_classes):
    mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
mean_tpr /= n_classes
fpr["macro"] = all_fpr; tpr["macro"] = mean_tpr; roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

# ====== 4. 绘制高标准学术 ROC 图 ======
fig, ax = plt.subplots(figsize=(15, 13))

colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
linestyles = ['-', '--', '-.', ':', '-', '--', '-.', ':']
markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p']

# 绘制宏平均和微平均
ax.plot(fpr["micro"], tpr["micro"], label=f'Micro-average (area = {roc_auc["micro"]:0.4f})',
        color='deeppink', linestyle=':', linewidth=4, alpha=0.6)
ax.plot(fpr["macro"], tpr["macro"], label=f'Macro-average (area = {roc_auc["macro"]:0.4f})',
        color='navy', linestyle=':', linewidth=4, alpha=0.6)

# 循环绘制 8 个类别的主曲线
for i in range(n_classes):
    ax.plot(fpr[i], tpr[i], color=colors[i], linestyle=linestyles[i],
            marker=markers[i], markevery=0.15, markersize=10, lw=3, alpha=0.85,
            label=f'ROC {rock_classes[i]} (AUC = {roc_auc[i]:0.4f})')

ax.plot([0, 1], [0, 1], 'k--', lw=2)

# ------ 创建局部放大图 (Inset Axes) ------
axins = ax.inset_axes([0.15, 0.55, 0.35, 0.35])

for i in range(n_classes):
    axins.plot(fpr[i], tpr[i], color=colors[i], linestyle=linestyles[i],
               marker=markers[i], markevery=0.03, markersize=8, lw=3, alpha=0.85)

axins.set_xlim(-0.01, 0.15)
axins.set_ylim(0.85, 1.01)

axins.set_xticks([])
axins.set_yticks([])
axins.grid(True, linestyle=':', alpha=0.5)

ax.indicate_inset_zoom(axins, edgecolor="black", alpha=0.8, linewidth=1.5)
# -----------------------------------------

# ====== 5. 设置主图表格式 ======
ax.set_xlim([-0.02, 1.02])
ax.set_ylim([-0.02, 1.05])

# 【核心修改】恢复标题为36，刻度数字（ticks）调为25
ax.set_xlabel('False Positive Rate', fontsize=36)
ax.set_ylabel('True Positive Rate', fontsize=36)
ax.set_title('', fontsize=36, pad=20)

# 修改刻度字号（ticks）
ax.tick_params(axis='both', which='major', labelsize=25)

ax.legend(loc="lower right", framealpha=0.9, edgecolor='black',
          prop={'family': 'Arial', 'weight': 'bold', 'size': 13}, ncol=2)
ax.grid(True, linestyle='--', alpha=0.5)

# ====== 6. 保存并展示 ======
pdf_path = os.path.join(results_dir, "ROC_Curve_Final_Ticks25.pdf")
png_path = os.path.join(results_dir, "ROC_Curve_Final_Ticks25.png")

plt.tight_layout()
plt.savefig(pdf_path, format='pdf', bbox_inches='tight')
plt.savefig(png_path, dpi=300, bbox_inches='tight')
print(f"✅ 刻度字号（ticks）已调整为25，横纵标题恢复为36，图像已保存！")

plt.show()