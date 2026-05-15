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

print(f"✅ 数据加载完毕。原始特征数: {X_test.shape[1]}")
print("🚀 正在计算全量 SHAP 值，请稍候...")

# ====== 3. 计算 SHAP 值 (必须用全量数据) ======
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

if isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3:
    shap_values_list = [shap_values[:, :, i] for i in range(shap_values.shape[2])]
else:
    shap_values_list = shap_values

# ====== 4. 【核心新增】物理过滤逻辑 (仅保留 >= 200 cm^-1) ======
# 创建一个布尔索引，找出所有大于等于 200 的位置
valid_indices = raman_shifts >= 200.0

# 过滤拉曼位移坐标和特征名称
filtered_raman_shifts = raman_shifts[valid_indices]
filtered_feature_names = [f"{val:.1f} cm$^{{-1}}$" for val in filtered_raman_shifts]

# 过滤测试集特征 (用于蜂巢图的颜色映射)
filtered_X_test = X_test[:, valid_indices]

# 过滤 SHAP 值矩阵 (遍历 8 个类别的矩阵，分别切片)
filtered_shap_values_list = []
for sv_matrix in shap_values_list:
    filtered_shap_values_list.append(sv_matrix[:, valid_indices])

print(f"✂️ 过滤完成！已剔除 < 200 cm^-1 的波段。")
print(f"👉 绘图保留特征数: {len(filtered_raman_shifts)} (范围: {filtered_raman_shifts[0]:.1f} -> {filtered_raman_shifts[-1]:.1f} cm^-1)")

# ====== 5. 绘制过滤后的 SHAP 解释图表 ======

# ------ 图 A：全局多分类特征重要性条形图 ------
plt.figure(figsize=(12, 10))

shap.summary_plot(filtered_shap_values_list, filtered_X_test,
                  feature_names=filtered_feature_names,
                  class_names=rock_classes, max_display=15, show=False)

# 把 \ge 改成 \geq
plt.title("Global SHAP Feature Importance (Raman Shifts $\geq$ 200 cm$^{-1}$)", fontsize=30, pad=20)
plt.xlabel("Mean |SHAP value| (Average impact on model output magnitude)", fontsize=25)
plt.tick_params(axis='both', which='major', labelsize=16)

save_path_global = os.path.join(results_dir, "SHAP_Global_BarPlot_Filtered.png")
plt.savefig(save_path_global, dpi=300, bbox_inches='tight')
print(f"✅ 过滤后的全局条形图已保存至: {save_path_global}")
plt.show()

# ------ 图 B：针对 Class 0 的蜂巢图 ------
target_class_idx = 0
plt.figure(figsize=(12, 10))

shap.summary_plot(filtered_shap_values_list[target_class_idx], filtered_X_test,
                  feature_names=filtered_feature_names,
                  max_display=15, show=False)

# 把 \ge 改成 \geq
plt.title(f"SHAP Swarm Plot for {rock_classes[target_class_idx]} ($\geq$ 200 cm$^{-1}$)", fontsize=30, pad=20)
plt.xlabel("SHAP value (Impact on model output)", fontsize=25)
plt.tick_params(axis='both', which='major', labelsize=16)

save_path_swarm = os.path.join(results_dir, f"SHAP_Swarm_Class_{target_class_idx}_Filtered.png")
plt.savefig(save_path_swarm, dpi=300, bbox_inches='tight')
print(f"✅ 过滤后的 Class {target_class_idx} 蜂巢图已保存至: {save_path_swarm}")
plt.show()