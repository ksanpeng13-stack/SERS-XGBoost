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

# ====== 2. 路径与数据加载 ======
archive_dir = r"E:\Pycharm_data\Paper1\Major\SHAP"
results_dir = r"E:\Pycharm_data\Paper1\Major\Models\Models\XGBoost\XGBoost_Fingerprint"
model_path = r"E:\Pycharm_data\Paper1\Major\Models\Models\XGBoost\XGBoost_Fingerprint\best_XGBoost_fingerprint.pkl"

# 读取截断后的测试集特征和对应的物理坐标
X_test_cut = np.load(os.path.join(results_dir, 'X_test_cut.npy'))
raman_shifts = np.load(os.path.join(archive_dir, 'raman_shifts_fingerprint.npy'))
model = joblib.load(model_path)

rock_classes = [f'Class {i}' for i in range(8)]
feature_names = [f"{val:.1f} cm$^{{-1}}$" for val in raman_shifts]

print(f"✅ 指纹区数据加载完毕！特征数: {X_test_cut.shape[1]}")
print("🚀 正在计算指纹区纯净版 SHAP 值，请稍候...")

# ====== 3. 计算 SHAP 值 ======
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test_cut)

if isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3:
    shap_values_list = [shap_values[:, :, i] for i in range(shap_values.shape[2])]
else:
    shap_values_list = shap_values

# ====== 4. 绘制并保存 SHAP 图表 ======

# ------ 图 A：全局多分类特征重要性条形图 ------
print("📊 正在生成全局特征重要性条形图...")
plt.figure(figsize=(12, 10))

shap.summary_plot(shap_values_list, X_test_cut, feature_names=feature_names,
                  class_names=rock_classes, max_display=15, show=False)

# 标题直接写明波段范围，干脆利落
plt.title("Global SHAP Feature Importance (200 - 1800 cm$^{-1}$)", fontsize=30, pad=20)
plt.xlabel("Mean |SHAP value| (Average impact on model output magnitude)", fontsize=25)
plt.tick_params(axis='both', which='major', labelsize=16)

save_path_global = os.path.join(results_dir, "SHAP_Global_BarPlot_Fingerprint.png")
plt.savefig(save_path_global, dpi=300, bbox_inches='tight')
plt.show()

# ------ 图 B：批量生成 8 个类别的蜂巢图 ------
print("🚀 正在批量生成 8 个类别的指纹区蜂巢图...")

for i in range(8):
    plt.figure(figsize=(12, 10))

    shap.summary_plot(shap_values_list[i], X_test_cut, feature_names=feature_names,
                      max_display=15, show=False)

    plt.title(f"SHAP Swarm Plot for {rock_classes[i]} (200 - 1800 cm$^{{-1}}$)", fontsize=30, pad=20)
    plt.xlabel("SHAP value (Impact on model output)", fontsize=25)
    plt.tick_params(axis='both', which='major', labelsize=16)

    save_path_swarm = os.path.join(results_dir, f"SHAP_Swarm_Class_{i}_Fingerprint.png")
    plt.savefig(save_path_swarm, dpi=300, bbox_inches='tight')
    plt.close()  # 及时释放内存

    print(f"  ✅ {rock_classes[i]} 蜂巢图已保存！")

print(f"\n🎉 大功告成！所有指纹区 SHAP 高清图表已保存至: {results_dir}")