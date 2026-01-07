'''
    @Project   :pythonProject 
    @FileName  :随机森林算法(sklearn实现).py
    @Time      :2025/12/22-11:42
    @Author    :34299
'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, learning_curve  # 导入数据集划分和学习曲线工具
from sklearn.preprocessing import StandardScaler, OneHotEncoder, KBinsDiscretizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, confusion_matrix
import seaborn as sns  # 用于绘制混淆矩阵

# 解决中文显示问题
plt.rcParams["font.sans-serif"] = ["SimHei"]  # 黑体
plt.rcParams["axes.unicode_minus"] = False    # 解决负号显示问题

# 数据加载
df = pd.read_csv('D:/陈露/共享单车/hour.csv', sep=',')

# 定义特征与目标变量（将连续目标变量转为分类）
x = df.drop(['instant', 'dteday', 'casual', 'registered', 'cnt'], axis=1)  # 去掉不需要的列
y_continuous = df['cnt']  # 原始连续值
print(y_continuous)
# 连续值离散化（转为3类）
discretize = KBinsDiscretizer(n_bins=3, encode='ordinal', strategy='quantile')  # 初始化离散化工具：3个分箱，有序编码，基于分位数划分
y = discretize.fit_transform(y_continuous.values.reshape(-1, 1)).flatten()

# 划分类别型与数值型特征
categorical_features = ['season', 'yr', 'mnth', 'hr', 'holiday', 'weekday', 'workingday', 'weathersit']
numeric_features = ['temp', 'atemp', 'hum', 'windspeed']

# 预处理
preprocessor = ColumnTransformer(transformers=[('num', StandardScaler(), numeric_features),  # 数值特征：标准化（均值为0，方差为1）
                                               ('cat', OneHotEncoder(handle_unknown='ignore'),  # 特征编码:处理测试集未知类别
                                                categorical_features)])

# 数据集划分
x_train, x_test, y_train, y_test = train_test_split(x, y,
                                                    test_size=0.2,
                                                    random_state=42,
                                                    stratify=y)  # 按目标变量分布分层抽样

# 创建随机森林模型
model = Pipeline(steps=[('preprocessor', preprocessor),
                        ('classifier', RandomForestClassifier(random_state=42,
                                                              n_estimators=100,
                                                              max_depth=20))])

# 训练模型
model.fit(x_train, y_train)
best_rf = model

# 模型评估
y_pred = best_rf.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='macro')
print("随机森林分类模型评估结果（hour.csv）:")
print(f"准确率（Accuracy）: {accuracy:.4f}")
print(f"精确率（Precision）: {precision:.4f}")


# 学习曲线
def plot_learning_curve(estimator, title, x, y, ylim=None, cv=None,
                        n_jobs=None, train_sizes=np.linspace(.1, 1.0, 5)):
    plt.figure(figsize=(10, 6))
    plt.title(title)
    if ylim is not None:
        plt.ylim(*ylim)
    plt.xlabel("训练样本数")
    plt.ylabel("准确率")
    # 计算学习曲线数据
    train_sizes, train_scores, test_scores = learning_curve(
        estimator, x, y, cv=cv, n_jobs=n_jobs, train_sizes=train_sizes,
        scoring="accuracy")  # 用准确率作为评价指标
    # 计算均值和标准差
    train_scores_mean = np.mean(train_scores, axis=1)
    train_scores_std = np.std(train_scores, axis=1)
    test_scores_mean = np.mean(test_scores, axis=1)
    test_scores_std = np.std(test_scores, axis=1)
    plt.grid()
    # 绘制训练集误差范围
    plt.fill_between(train_sizes, train_scores_mean - train_scores_std,
                     train_scores_mean + train_scores_std, alpha=0.1, color="r")
    # 绘制验证集误差范围
    plt.fill_between(train_sizes, test_scores_mean - test_scores_std,
                     test_scores_mean + test_scores_std, alpha=0.1, color="g")
    # 绘制训练集曲线
    plt.plot(train_sizes, train_scores_mean, 'o-', color="r", label="训练集")
    # 绘制验证集曲线
    plt.plot(train_sizes, test_scores_mean, 'o-', color="g", label="验证集")
    plt.legend(loc="best")
    plt.savefig('random_forest_learning_curve.png', dpi=300, bbox_inches='tight')
    return plt


plot_learning_curve(best_rf, "随机森林学习曲线", x_train, y_train, cv=5)
plt.show()

# 混淆矩阵
cm = confusion_matrix(y_test, y_pred)   # 计算混淆矩阵
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=[f"类别{i}" for i in range(3)],  # x轴标签：类别0/1/2
            yticklabels=[f"类别{i}" for i in range(3)])  # y轴标签：类别0/1/2（代表低/中/高使用量）
plt.xlabel("预测类别")
plt.ylabel("真实类别")
plt.title("随机森林混淆矩阵")
plt.savefig('random_forest_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()