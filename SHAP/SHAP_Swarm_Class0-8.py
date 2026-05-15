import os
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

# ====== 1. 全局字体与字重设置 ======
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'

# ====== 2. 加载数据、模型与物理坐标 ======
results_dir = r"E:\Pycharm_data\Paper1\Major\SHAP"
model_path = r"E:\Pycharm_data\Paper1\Major\Models\Models\XGBoost\best_XGBoost.pkl"

X_test = np.load(os.path.join(results_dir, 'X_test.npy'))
raman_shifts = np.load(os.path.join(results_dir, 'raman_shifts.npy'))
model = joblib.load(model_path)
rock_classes = [f'Class {i}' for i in range(8)]

print(f"✅ 数据加载完毕。正在计算全量 SHAP 值...")

# ====== 3. 计算并过滤 SHAP 值 ======
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

if isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3:
    shap_values_list = [shap_values[:, :, i] for i in range(shap_values.shape[2])]
else:
    shap_values_list = shap_values

# 物理过滤逻辑 (仅保留 >= 200 cm^-1)
valid_indices = raman_shifts >= 200.0
filtered_raman_shifts = raman_shifts[valid_indices]
filtered_feature_names = [f"{val:.1f} cm$^{{-1}}$" for val in filtered_raman_shifts]
filtered_X_test = X_test[:, valid_indices]

filtered_shap_values_list = []
for sv_matrix in shap_values_list:
    filtered_shap_values_list.append(sv_matrix[:, valid_indices])

# ====== 4. 批量绘制所有 8 个类别的蜂巢图 ======
print("🚀 正在批量生成 8 个类别的过滤版蜂巢图...")

for i in range(8):
    plt.figure(figsize=(12, 10))

    # 画图
    shap.summary_plot(filtered_shap_values_list[i], filtered_X_test,
                      feature_names=filtered_feature_names,
                      max_display=15, show=False)

    # 设置标题和标签 (使用 \geq 避免 LaTeX 解析报错)
    plt.title(f"SHAP Swarm Plot for {rock_classes[i]} ($\geq$ 200 cm$^{{-1}}$)", fontsize=30, pad=20)
    plt.xlabel("SHAP value (Impact on model output)", fontsize=25)
    plt.tick_params(axis='both', which='major', labelsize=16)

    # 保存图片
    save_path_swarm = os.path.join(results_dir, f"SHAP_Swarm_Class_{i}_Filtered.png")
    plt.savefig(save_path_swarm, dpi=300, bbox_inches='tight')

    # 【核心】画完一张关一张，防止后台堆积导致内存溢出
    plt.close()

    print(f"✅ {rock_classes[i]} 蜂巢图已保存！")

print(f"🎉 全部 8 张蜂巢图批量生成完毕！快去 {results_dir} 文件夹里查看吧！")