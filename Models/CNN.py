import os
import numpy as np
import pandas as pd
import time
import psutil
import joblib
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from pynvml import *
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ==========================================
# 1. 核心路径设置
# ==========================================
data_dir = r"E:\Pycharm_data\Paper1\Major\Dataset\1600_data_train"
csv_path = r"E:\Pycharm_data\Paper1\Major\Dataset\raw_train_labels.csv"
base_dir = r"E:\Pycharm_data\Paper1\Major\Models\Models\1D-CNN"

# 【新增】归档路径，用于读取之前生成的真实物理坐标
archive_dir = r"E:\Pycharm_data\Paper1\Major\SHAP"

# 【修改】新建专属指纹区文件夹，防止覆盖全波段模型
model_save_dir = os.path.join(base_dir, "CNN_Fingerprint")
results_csv_path = os.path.join(model_save_dir, "all_models_evaluation_results.csv")

os.makedirs(model_save_dir, exist_ok=True)


# ==========================================
# 2. 数据读取与资源监测 (带截断功能)
# ==========================================
def load_spectrum(file_path, mask):
    data = np.genfromtxt(file_path, skip_header=1, delimiter='\t')
    data = data[~np.isnan(data).any(axis=1)]
    # 【核心】应用布尔掩码，仅返回 200-1800 cm^-1 区间的数据
    return data[:, 1][mask]


def get_resource_usage(device_type):
    if device_type == 'cuda' and torch.cuda.is_available():
        try:
            nvmlInit()
            handle = nvmlDeviceGetHandleByIndex(0)
            return nvmlDeviceGetMemoryInfo(handle).used / 1024 ** 2  # MB
        except:
            return 0
    return psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2  # MB


# ==========================================
# 3. 定义 1D-CNN 神经网络架构
# ==========================================
class SERS_1D_CNN(nn.Module):
    def __init__(self, num_classes):
        super(SERS_1D_CNN, self).__init__()
        # 特征提取层
        self.features = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=16, kernel_size=7, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)  # 无论光谱多长，自适应池化到固定大小
        )
        # 分类层
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),  # 防止过拟合
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)  # 展平
        x = self.classifier(x)
        return x


# ==========================================
# 4. PyTorch 包装器
# ==========================================
class PyTorchCNNWrapper:
    def __init__(self, epochs=50, batch_size=32, lr=0.001, device='cuda'):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.device = torch.device('cuda' if torch.cuda.is_available() and device == 'cuda' else 'cpu')
        self.model = None

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.label_map = {label: idx for idx, label in enumerate(self.classes_)}
        y_mapped = np.array([self.label_map[l] for l in y])

        X_tensor = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(self.device)
        y_tensor = torch.tensor(y_mapped, dtype=torch.long).to(self.device)

        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.model = SERS_1D_CNN(num_classes=len(self.classes_)).to(self.device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

        self.model.train()
        for epoch in range(self.epochs):
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
        return self

    def predict(self, X):
        self.model.eval()
        X_tensor = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(self.device)
        dataset = TensorDataset(X_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)

        preds = []
        with torch.no_grad():
            for batch_X in loader:
                outputs = self.model(batch_X[0])
                _, predicted = torch.max(outputs.data, 1)
                preds.extend(predicted.cpu().numpy())

        reverse_map = {idx: label for label, idx in self.label_map.items()}
        return np.array([reverse_map[p] for p in preds])

    # 【新增】为后续画 ROC 和做特征归因准备的软概率输出函数
    def predict_proba(self, X):
        self.model.eval()
        X_tensor = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(self.device)
        dataset = TensorDataset(X_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)

        probs = []
        with torch.no_grad():
            for batch_X in loader:
                outputs = self.model(batch_X[0])
                # 使用 softmax 将网络输出转换为概率分布
                prob = torch.softmax(outputs, dim=1)
                probs.extend(prob.cpu().numpy())
        return np.array(probs)


# ==========================================
# 5. 核心评估引擎
# ==========================================
def run_and_save_single_model(model_name, model_instance, X, y, eval_device='cpu'):
    print(f"\n" + "=" * 50)
    print(f"🚀 正在启动评测: {model_name} ({eval_device.upper()})")
    print("=" * 50)

    best_model_path = os.path.join(model_save_dir, f"best_{model_name.replace(' ', '_')}_fingerprint.pkl")

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    fold_metrics = []
    best_acc = 0

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        start_time = time.time()
        start_mem = get_resource_usage(eval_device)

        model_instance.fit(X_train, y_train)
        y_pred = model_instance.predict(X_val)

        end_mem = get_resource_usage(eval_device)
        duration = time.time() - start_time

        acc = accuracy_score(y_val, y_pred)
        prec = precision_score(y_val, y_pred, average='macro', zero_division=0)
        rec = recall_score(y_val, y_pred, average='macro', zero_division=0)
        f1 = f1_score(y_val, y_pred, average='macro', zero_division=0)

        mem_used = max(0, end_mem - start_mem)
        fold_metrics.append({'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1, 'time': duration, 'mem': mem_used})

        if acc > best_acc:
            best_acc = acc
            joblib.dump(model_instance, best_model_path)

        print(f"  -- Fold {fold + 1:02d}/10 | Acc: {acc:.4f} | Time: {duration:.2f}s | Mem/VRAM: {mem_used:.1f}MB")

    print(f"\n✅ {model_name} 10折交叉验证完成!")

    avg_metrics = {
        'Model': model_name + "_Fingerprint",
        'Accuracy': np.mean([m['acc'] for m in fold_metrics]),
        'Precision': np.mean([m['prec'] for m in fold_metrics]),
        'Recall': np.mean([m['rec'] for m in fold_metrics]),
        'F1-Score': np.mean([m['f1'] for m in fold_metrics]),
        'Avg_Time(s)': np.mean([m['time'] for m in fold_metrics]),
        'Peak_Mem(MB)': np.max([m['mem'] for m in fold_metrics]),
        'Device': eval_device
    }

    df_new = pd.DataFrame([avg_metrics])
    if os.path.exists(results_csv_path):
        df_existing = pd.read_csv(results_csv_path)
        df_existing = df_existing[df_existing['Model'] != avg_metrics['Model']]
        df_final = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df_final = df_new

    df_final.to_csv(results_csv_path, index=False)
    print(f"📊 评测指标已更新至汇总表!")


# ==========================================
# 6. 主程序执行区
# ==========================================
if __name__ == "__main__":
    print("📂 正在加载真实物理坐标并生成截断掩码 (200-1800)...")
    old_raman_shifts = np.load(os.path.join(archive_dir, 'raman_shifts.npy'))
    mask = (old_raman_shifts >= 200.0) & (old_raman_shifts <= 1800.0)

    print("\n📂 开始加载 SERS 光谱数据与标签...")
    df = pd.read_csv(csv_path)
    X_list, y_list = [], []

    for _, row in df.iterrows():
        file = row['filename']
        label = row['label']
        file_path = os.path.join(data_dir, file)
        if os.path.exists(file_path):
            # 将掩码传入
            X_list.append(load_spectrum(file_path, mask))
            y_list.append(label)

    X = np.array(X_list)
    y = np.array(y_list)
    print(f"✅ 数据加载完毕！截断后的特征矩阵形状: {X.shape}")

    # 判断是否有可用的 GPU
    use_device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🖥️ 检测到计算设备: {use_device.upper()}")

    # ---------------------------------------------------------
    # 评测模型：1D-CNN
    # 参数: epochs=50 (训练轮数), batch_size=32 (批次大小)
    # ---------------------------------------------------------
    cnn_model = PyTorchCNNWrapper(epochs=50, batch_size=32, lr=0.001, device=use_device)

    # 启动评测！
    run_and_save_single_model("1D-CNN", cnn_model, X, y, eval_device=use_device)
    print("\n🎉 CNN 运行完毕！最佳模型已封存。")