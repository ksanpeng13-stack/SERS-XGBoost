import os
import numpy as np
import pandas as pd
import time
import psutil
import joblib
import torch
from pynvml import *
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier

# ==========================================
# 1. 路径设置
# ==========================================
data_dir = r"E:\Pycharm_data\Paper1\Major\Dataset\1600_data_train"
csv_path = r"E:\Pycharm_data\Paper1\Major\Dataset\raw_train_labels.csv"
base_dir = r"E:\Pycharm_data\Paper1\Major\Models\Models\XGBoost"

# 【新增】结果存档路径（用于读取和保存拉曼位移坐标）
archive_dir = r"E:\Pycharm_data\Paper1\Major\SHAP"

# 【修改】新建一个专属指纹区的文件夹，防止覆盖你之前的全波段模型
model_save_dir = os.path.join(base_dir, "XGBoost_Fingerprint")
results_csv_path = os.path.join(model_save_dir, "all_models_evaluation_results.csv")

os.makedirs(model_save_dir, exist_ok=True)
os.makedirs(archive_dir, exist_ok=True)


# ==========================================
# 2. 数据读取辅助函数
# ==========================================
# 【修改】加入 mask 参数，在读取时直接截断无用波段
def load_spectrum(file_path, mask):
    data = np.genfromtxt(file_path, skip_header=1, delimiter='\t')
    data = data[~np.isnan(data).any(axis=1)]  # 删除异常行
    intensity = data[:, 1]
    return intensity[mask]  # 应用布尔掩码，只返回 200-1800 的数据


# ==========================================
# 3. 资源监测辅助函数
# ==========================================
def get_resource_usage(device='cpu'):
    if device == 'cuda' and torch.cuda.is_available():
        try:
            nvmlInit()
            handle = nvmlDeviceGetHandleByIndex(0)
            return nvmlDeviceGetMemoryInfo(handle).used / 1024 ** 2  # MB
        except:
            return 0
    return psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2  # MB


# ==========================================
# 4. 核心运行与保存函数
# ==========================================
def run_and_save_single_model(model_name, model_instance, X, y, device='cpu'):
    print(f"\n🚀 开始评测并存档: {model_name} ({device.upper()})")

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    fold_metrics = []

    best_acc = 0
    best_model_path = os.path.join(model_save_dir, f"best_{model_name}_fingerprint.pkl")

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        start_time = time.time()
        start_mem = get_resource_usage(device)

        # 训练与预测
        model_instance.fit(X_train, y_train)
        y_pred = model_instance.predict(X_val)

        end_mem = get_resource_usage(device)
        duration = time.time() - start_time

        # 计算当前折指标
        acc = accuracy_score(y_val, y_pred)
        prec = precision_score(y_val, y_pred, average='macro', zero_division=0)
        rec = recall_score(y_val, y_pred, average='macro', zero_division=0)
        f1 = f1_score(y_val, y_pred, average='macro', zero_division=0)

        fold_metrics.append(
            {'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1, 'time': duration, 'mem': max(0, end_mem - start_mem)})

        # 保存最佳模型
        if acc > best_acc:
            best_acc = acc
            joblib.dump(model_instance, best_model_path)

        # 实时打印每折进度
        print(
            f"  -- Fold {fold + 1}/10 | Acc: {acc:.4f} | Time: {duration:.2f}s | Mem: {max(0, end_mem - start_mem):.1f}MB")

    print(f"\n✅ {model_name} 10折运行完毕!")
    print(f"📦 最优模型已保存至: {best_model_path} (Best Fold Accuracy: {best_acc:.4f})")

    # 汇总计算平均值
    avg_metrics = {
        'Model': model_name + "_Fingerprint",
        'Accuracy': np.mean([m['acc'] for m in fold_metrics]),
        'Precision': np.mean([m['prec'] for m in fold_metrics]),
        'Recall': np.mean([m['rec'] for m in fold_metrics]),
        'F1-Score': np.mean([m['f1'] for m in fold_metrics]),
        'Avg_Time(s)': np.mean([m['time'] for m in fold_metrics]),
        'Peak_Mem(MB)': np.max([m['mem'] for m in fold_metrics]),
        'Device': device
    }

    # 追加写入全局 CSV
    df_new = pd.DataFrame([avg_metrics])
    if os.path.exists(results_csv_path):
        df_existing = pd.read_csv(results_csv_path)
        df_existing = df_existing[df_existing['Model'] != avg_metrics['Model']]
        df_final = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df_final = df_new

    df_final.to_csv(results_csv_path, index=False)
    print(f"📊 评估指标已更新至: {results_csv_path}")


# ==========================================
# 5. 主程序执行区
# ==========================================
if __name__ == "__main__":
    print("📂 正在加载真实物理坐标并生成截断掩码 (200-1800)...")

    # 读取之前提取的真实拉曼位移
    old_raman_shifts = np.load(os.path.join(archive_dir, 'raman_shifts.npy'))

    # 【核心逻辑】创建布尔掩码，只保留 200 到 1800 之间的特征
    mask = (old_raman_shifts >= 200.0) & (old_raman_shifts <= 1800.0)
    new_raman_shifts = old_raman_shifts[mask]

    # 保存新的坐标轴，供后续 SHAP 画图直接使用
    np.save(os.path.join(archive_dir, 'raman_shifts_fingerprint.npy'), new_raman_shifts)
    print(f"✅ 光谱截断掩码准备完毕！特征维度从 {len(old_raman_shifts)} 降至 {len(new_raman_shifts)}。")

    print("\n📂 开始读取 CSV 和光谱数据，请稍候...")
    df = pd.read_csv(csv_path)
    X_list = []
    y_list = []

    for _, row in df.iterrows():
        file = row['filename']
        label = row['label']
        file_path = os.path.join(data_dir, file)

        if not os.path.exists(file_path):
            print(f"⚠️ 文件不存在: {file}")
            continue

        # 将 mask 传给读取函数
        intensity = load_spectrum(file_path, mask)
        X_list.append(intensity)
        y_list.append(label)

    X = np.array(X_list)
    y = np.array(y_list)
    print(f"✅ 数据加载完毕！截断后的指纹区数据形状: {X.shape}\n")

    # 定义 XGBoost 模型参数
    xgb_model = XGBClassifier(
        n_estimators=150,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='mlogloss',
        random_state=42
    )

    # 启动评测
    run_and_save_single_model(model_name="XGBoost", model_instance=xgb_model, X=X, y=y, device='cpu')