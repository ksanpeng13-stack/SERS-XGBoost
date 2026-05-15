import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# 1. 加载混淆矩阵
file_path = r'E:\Pycharm_data\Paper1\Major\Models\Models\XGBoost\XGBoost_test_confusion_matrix.npy'
cm = np.load(file_path)

# 2. 计算百分比准确率 (行归一化)
cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

# 3. 设置全局字体属性
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['font.weight'] = 'bold'

# 4. 创建画布 (由于字号很大，保持较大的画布尺寸)
plt.figure(figsize=(15, 13))

# 5. 设置类别标签 (0-7)
tick_labels = [str(i) for i in range(8)]

# 6. 绘制热力图
# cbar_kws={'ticks': []} 用于初步隐藏刻度
ax = sns.heatmap(cm_percent,
                 annot=True,
                 fmt='.2%',
                 cmap='GnBu',
                 square=True,
                 xticklabels=tick_labels,
                 yticklabels=tick_labels,
                 annot_kws={"size": 16, "weight": "bold", "family": "Arial"},
                 cbar_kws={"shrink": 0.8, "ticks": []})

# 7. 彻底移除 Colorbar 的刻度线
cbar = ax.collections[0].colorbar
cbar.set_ticks([])

# 8. 设置坐标轴标签和刻度字号
label_font = {'family': 'Arial', 'weight': 'bold', 'size': 36}
plt.xlabel('Predicted Label', fontdict=label_font, labelpad=20)
plt.ylabel('True Label', fontdict=label_font, labelpad=20)

plt.xticks(fontsize=25, family='Arial', weight='bold')
plt.yticks(fontsize=25, family='Arial', weight='bold')

# 9. 调整布局并以 600 DPI 保存
plt.tight_layout()

# 保存路径可以根据需要修改
save_path = r'E:\Pycharm_data\Paper1\Major\Models\Models\XGBoost\XGBoost_CM_600DPI.png'
plt.savefig(save_path, dpi=600, bbox_inches='tight')

plt.show()