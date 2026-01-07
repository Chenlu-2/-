'''
    @Project   :pythonProject 
    @FileName  :逻辑回归(自编).py
    @Time      :2025/12/23-12:23
    @Author    :34299
'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 解决中文显示问题
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


# 定义一个逻辑回归类
class Logistic_Regression:
    def __init__(self, learning_rate=0.01, max_iter=1000, penalty='l2', C=1.0, random_state=42):
        self.lr = learning_rate  # 学习率
        self.max_iter = max_iter
        self.penalty = penalty  # 正则化类型
        self.C = C  # 正则化强度倒数
        self.random_state = random_state
        self.models = []  # 存储多分类的多个二分类模型（权重和偏置
        self.classes_ = None

    def sigmoid(self, z):  # sigmoid激活函数
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def gradient_descent(self, x, y):  # 梯度下降训练模型（二分类）
        np.random.seed(self.random_state)
        n_samples, n_features = x.shape
        w = np.random.normal(0, 0.01, n_features)
        b = 0.0

        for _ in range(self.max_iter):  # 迭代训练
            z = np.dot(x, w) + b  # 线性预测
            y_pred = self.sigmoid(z)  # 概率预测
            dw = (1/n_samples) * np.dot(x.T, (y_pred - y))  # 权重梯度
            db = (1/n_samples) * np.sum(y_pred - y)  # 偏置梯度
            # 正则化（防止过拟合)
            if self.penalty == 'l2':
                dw += (1/self.C) * w
            elif self.penalty == 'l1':
                dw += (1/self.C) * np.sign(w)
            # 参数更新（梯度下降）
            w -= self.lr * dw
            b -= self.lr * db
        return w, b

    # 训练多分类模型
    def fit(self, x, y):
        X = np.array(x)
        y = np.array(y).astype(int)
        self.classes_ = np.unique(y)
        for v in self.classes_:  # 对每个类别训练一个二分类模型
            y_binary = np.where(y == v, 1, 0)  # 当前为1，其他为0
            w, b = self.gradient_descent(X, y_binary)  # 训练当前类别的二分类模型
            self.models.append((w, b))
        return self

    # 预测类别
    def predict(self, x):
        x = np.array(x)
        pre = []
        for w, b in self.models:  # 遍历每个二分类模型
            z = np.dot(x, w) + b
            pre.append(self.sigmoid(z))
        pre = np.array(pre).T
        pre = pre/pre.sum(axis=1, keepdims=True)  # 归一化概率（确保和为1）
        return self.classes_[np.argmax(pre, axis=1)]


# 计算准确率
def accuracy_score(y_true, y_pred):
    return np.mean(y_true == y_pred)


# 计算精确率
def precision_score(y_true, y_pred, average='macro'):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    classes = np.unique(y_true)
    precisions = []
    for v in classes:
        tp = np.sum((y_true == v) & (y_pred == v))
        fp = np.sum((y_true != v) & (y_pred == v))
        precisions.append(tp / (tp + fp) if (tp + fp) > 0 else 0)  # 精确率=tp/(tp+fp)，避免除零
    if average == 'macro':
        return np.mean(precisions)
    return precisions


# 计算混淆矩阵
def confusion_matrix(y_true, y_pred):
    classes = np.unique(np.concatenate([y_true, y_pred]))  # 获取所有出现过的类别
    n_classes = len(classes)
    cm = np.zeros((n_classes, n_classes), dtype=int)  # 初始化混淆矩阵（全零）
    for t, p in zip(y_true, y_pred):  # 遍历每个样本的真实值和预测值
        cm[t, p] += 1
    return cm


# 混淆矩阵
def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, cmap=plt.cm.Blues)
    plt.title('混淆矩阵')
    plt.colorbar()
    # 填充数值
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha='center', va='center',
                     color='white' if cm[i, j] > cm.max()/2 else 'black')  # 真实类别为i，预测类别为j
    plt.xlabel('预测类别')
    plt.ylabel('真实类别')
    plt.savefig('confusion_matrix.png', dpi=300)
    plt.show()


if __name__ == "__main__":
    df = pd.read_csv('D:/陈露/共享单车/day.csv', sep=',')
    x = df.drop(['instant', 'dteday', 'casual', 'registered', 'cnt'], axis=1).values
    y_continuous = df['cnt'].values
    # print(y_continuous)

    # 离散化
    bins = np.unique(np.percentile(y_continuous, [33.3, 66.7]))
    y = np.digitize(y_continuous, bins, right=True)  # 离散化：<=33.3%为0，33.3%-66.7%为1，>66.7%为2
    print(y)
    # 标准化
    x = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-8)  # +1e-8：避免除零
    print(x)
    # 分层划分数据集
    np.random.seed(42)
    train_idx, test_idx = [], []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        np.random.shuffle(idx)
        test_idx.extend(idx[:int(len(idx)*0.2)])   # 将当前类别样本的前 20% 的索引加入到 test_idx 列表中
        train_idx.extend(idx[int(len(idx)*0.2):])  # 将当前类别样本的剩余 80% 的索引加入到 train_idx 列表中
    x_train, x_test = x[train_idx], x[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    # print(x_train)
    # print(x_test)
    # print(y_test)
    # print(y_train)
    # 训练与评估
    model = Logistic_Regression(learning_rate=0.01, max_iter=1000)
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='macro')
    print(f"准确率: {acc:.4f}")
    print(f"精确率: {prec:.4f}")

    # 绘制混淆矩阵
    plot_confusion_matrix(y_test, y_pred)