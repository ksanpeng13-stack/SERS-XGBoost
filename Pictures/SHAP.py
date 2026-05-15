import os
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches

# ====== 1. 全局样式设置 ======
# 严格遵循上午的字体、字重设定
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.unicode_minus'] = False

# ====== 2. 路径与数据加载 ======
archive_dir = r"E:\Pycharm_data\Paper1\Major\SHAP"
results_dir = r"E:\Pycharm_data\Paper1\Major\Models\Models\XGBoost\XGBoost_Fingerprint"
model_path = r"E:\Pycharm_data\Paper1\Major\Models\Models\XGBoost\XGBoost_Fingerprint\best_XGBoost_fingerprint.pkl"

if not os.path.exists(results_dir):
    os.makedirs(results_dir)

print("🚀 正在加载数据...")
X_test_cut = np.load(os.path.join(results_dir, 'X_test_cut.npy'))
raman_shifts = np.load(os.path.join(archive_dir, 'raman_shifts_fingerprint.npy'))
model = joblib.load(model_path)

rock_classes = [f'Class {i}' for i in range(8)]
feature_names = [f"{val:.1f} cm$^{{-1}}$" for val in raman_shifts]

# ====== 3. 计算 SHAP 值 ======
print("🧠 正在计算 TreeExplainer SHAP 值...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test_cut)

if isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3:
    shap_values_list = [shap_values[:, :, i] for i in range(shap_values.shape[2])]
else:
    shap_values_list = shap_values

# ====== 4. 配色方案 ======
palette = sns.color_palette("Set2", 8)
custom_cmap = mcolors.ListedColormap(palette)

# ====== 5. 绘制并保存图表 ======

# --- 图 A：全局多分类特征重要性条形图 ---
print("📊 正在生成全局条形图 (优化画布比例)...")
# ⭐️ 画布尺寸调整为 (16, 12)，让宽幅更大，适配大字号
fig, ax = plt.subplots(figsize=(16, 12))

shap.summary_plot(
    shap_values_list,
    X_test_cut,
    feature_names=feature_names,
    class_names=rock_classes,
    max_display=15,
    color=custom_cmap,
    show=False
)

# 保持字号设定完全不动
plt.title("Global SHAP Feature Importance", fontsize=25, pad=20)
plt.xlabel("Mean |SHAP value|", fontsize=25)
plt.tick_params(axis='both', which='major', labelsize=16)

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# 强制顺序图例
legend = ax.get_legend()
if legend:
    legend.remove()

legend_patches = [mpatches.Patch(color=palette[i], label=rock_classes[i]) for i in range(8)]
plt.legend(handles=legend_patches, loc='lower right', fontsize=16, frameon=True, ncol=2)

save_path_global = os.path.join(results_dir, "SHAP_Global_BarPlot_Enhanced.png")
plt.savefig(save_path_global, dpi=450, bbox_inches='tight')
plt.show()

# --- 图 B：批量生成 8 个类别的蜂巢图 ---
print("🚀 正在批量生成 8 个类别的指纹区蜂巢图...")

for i in range(8):
    # ⭐️ 画布尺寸同步调整为 (16, 12)
    plt.figure(figsize=(16, 12))

    shap.summary_plot(
        shap_values_list[i],
        X_test_cut,
        feature_names=feature_names,
        max_display=15,
        show=False,
        cmap="coolwarm"
    )

    # 保持字号设定完全不动
    plt.title(f"SHAP Swarm Plot: {rock_classes[i]}", fontsize=25, pad=20)
    plt.xlabel("SHAP value (Impact on model output)", fontsize=25)
    plt.tick_params(axis='both', which='major', labelsize=16)

    save_path_swarm = os.path.join(results_dir, f"SHAP_Swarm_Class_{i}_Enhanced.png")
    plt.savefig(save_path_swarm, dpi=600, bbox_inches='tight')
    plt.close()

print(f"\n🎉 大功告成！画布比例已调优，高清图表保存至: {results_dir}")