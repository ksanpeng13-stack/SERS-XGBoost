import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# ==================== 1. 加载数据 ====================
# 从CSV文件中读取数据
df = pd.read_csv('E:\Pycharm_data\Paper1\Major\Models\Models\Final_Test_Evaluation.csv')

# 提取模型名称和各项指标
models = df['Model'].tolist()
accuracy = df['Test_Accuracy'].tolist()
f1_score = df['Test_F1-Score'].tolist()
latency = df['Latency_per_sample(ms)'].tolist()
memory = df['Peak_Memory(MB)'].tolist()

# ==================== 2. 数据预处理 (用于雷达图) ====================
# 雷达图需要将效率指标（延迟、内存）转换为“越大越好”的形式
# 这里我们使用倒数，并进行归一化到0-1范围
def normalize_to_01(data):
    """将数据归一化到0-1范围"""
    return (np.array(data) - min(data)) / (max(data) - min(data))

# 归一化精度指标 (越大越好)
norm_accuracy = normalize_to_01(accuracy)
norm_f1 = normalize_to_01(f1_score)

# 处理效率指标：先取倒数（越大越好），再归一化
norm_latency_inv = normalize_to_01([1.0 / l for l in latency])
norm_memory_inv = normalize_to_01([1.0 / m for m in memory])

# 构建雷达图数据: 每个模型一个列表，顺序为 [Accuracy, F1-Score, 1/Latency, 1/Memory]
radar_data = []
for i in range(len(models)):
    radar_data.append([
        norm_accuracy[i],
        norm_f1[i],
        norm_latency_inv[i],
        norm_memory_inv[i]
    ])

# 雷达图的标签
labels = ['Accuracy', 'F1-Score', 'Speed (1/Latency)', 'Memory Efficiency (1/Memory)']
num_vars = len(labels)

# ==================== 3. 绘图配置 (严格遵循您的格式) ====================
# --- 字体设置 ---
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.unicode_minus'] = False

# 计算角度
angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
angles += angles[:1] # 闭合图形

# 创建图形
fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

# 定义颜色 (与您之前的脚本风格一致)
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

# 绘制每个模型的数据
for i, model_data in enumerate(radar_data):
    data = model_data + model_data[:1] # 闭合数据
    ax.plot(angles, data, linewidth=2.5, linestyle='solid', label=models[i], color=colors[i])
    ax.fill(angles, data, color=colors[i], alpha=0.1)

# --- 设置刻度和标签 ---
ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)

# 设置轴标签
plt.xticks(angles[:-1], labels, fontsize=25, fontweight='bold', fontfamily='Arial')

# 设置径向标签 (0.2, 0.4, 0.6, 0.8, 1.0)
ax.set_rlabel_position(30)
plt.yticks([0.2, 0.4, 0.6, 0.8, 1.0],
           ['0.2', '0.4', '0.6', '0.8', '1.0'],
           fontsize=20, fontweight='bold', fontfamily='Arial')
ax.tick_params(axis='y', labelsize=20, pad=10)

# 移除最外圈的框线
ax.spines['polar'].set_visible(False)

# 添加图例
legend = plt.legend(loc='upper right', bbox_to_anchor=(1.1, 1.1),
                    fontsize=20, prop={'family': 'Arial', 'weight': 'bold'})
# 确保图例文本也是加粗的
for text in legend.get_texts():
    text.set_weight('bold')

# 调整布局
plt.tight_layout()

# 显示图形
plt.show()