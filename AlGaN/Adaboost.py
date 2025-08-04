import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import palettable
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
# 读取数据
data1 = pd.read_excel("D:\excel\ML+DFT碱金属吸附AlGaN\\001xiu.xlsx")
data1 = data1.drop(data1.index[0])
data2 = data1.values
feature_names = data1.columns[:-2].tolist()
X = data2[:, :-2]
Y = data2[:, -2:]
scaler = MinMaxScaler()#归一化
X = scaler.fit_transform(X)
x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=95)
# 将归一化后的数据转换为DataFrame以便查看
x_train_df = pd.DataFrame(x_train, columns=feature_names)
x_test_df = pd.DataFrame(x_test, columns=feature_names)
print("归一化后的训练集前五行:")
print(x_train_df.head())
print("\n归一化后的测试集前五行:")
print(x_test_df.head())

# 定义两组不同的超参数
param_grid = [
    {
        'base_estimator__max_depth': 6,
        'n_estimators': 10,
    },
    {
        'base_estimator__max_depth': 7,
        'n_estimators':30,
    }
]

# 训练两个模型，每个模型使用不同的超参数
models = []
y_train_preds = []
y_test_preds = []
losses = {
    'r2': [],
    'mean_squared_error': [],
    'mean_absolute_error': []
}

for i in range(y_train.shape[1]):
    params = param_grid[i]
    estimator = DecisionTreeRegressor(max_depth=params.pop('base_estimator__max_depth'), random_state=42)
    ada = AdaBoostRegressor(estimator=estimator, **params, random_state=42)
    ada.fit(x_train, y_train[:, i])
    models.append(ada)
    y_train_pred = ada.predict(x_train)
    y_test_pred = ada.predict(x_test)
    y_train_preds.append(y_train_pred)
    y_test_preds.append(y_test_pred)
    # 计算训练集和测试集的损失函数
    for dataset, y_true, y_pred, name in [
        (y_train, y_train[:, i], y_train_pred, "Train"),
        (y_test, y_test[:, i], y_test_pred, "Test")
    ]:
        score_r2 = r2_score(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        losses['r2'].append((score_r2, name))
        losses['mean_squared_error'].append((mse, name))
        losses['mean_absolute_error'].append((mae, name))
        print(f"Target {i + 1} - {name}:")
        print(f"R2: {score_r2}")
        print(f"Mean Squared Error: {mse}")
        print(f"Root Mean Squared Error: {rmse}")
        print(f"Mean Absolute Error: {mae}")
        print("---------------------finished----------------------")

# 带边际分布的散点密度图
sns.set(style="whitegrid")
colors = ['#2da7e2', '#a5aaa3']
# 第一个目标
data1 = pd.DataFrame({
    'Actual': np.concatenate((y_train[:, 0], y_test[:, 0])),
    'Predicted': np.concatenate((models[0].predict(x_train), models[0].predict(x_test))),
    'Dataset': ['Train'] * len(y_train) + ['Test'] * len(y_test)
})
plt.figure(figsize=(6, 6))
sns.jointplot(data=data1, x='Actual', y='Predicted', kind='scatter', hue='Dataset',
              palette={"Train": colors[0], "Test": "#ff807f"}, height=6, ratio=10)
min_val = min(np.min(data1['Actual']), np.min(data1['Predicted']))
max_val = max(np.max(data1['Actual']), np.max(data1['Predicted']))
plt.plot([min_val, max_val], [min_val, max_val], color='yellow', linestyle='--', linewidth=2, label='Perfect Fit')
plt.xlabel('DFT-calculated Adsorption Energy', fontsize=15, fontweight='bold')
plt.ylabel('Predicted Adsorption Energy', fontsize=15, fontweight='bold')
#plt.title('Actual vs Predicted Target 1 Values', fontsize=16)


plt.legend(loc='upper left', fontsize=23)  # 设置图例字体大小为 12
plt.xticks(np.arange(-2, 0, 0.3))
plt.yticks(np.arange(-2, 0, 0.3))
plt.xticks(fontsize=22)  # 设置x轴刻度标签的字体大小
plt.yticks(fontsize=22)
plt.show()
# 第二个目标
data2 = pd.DataFrame({
    'Actual': np.concatenate((y_train[:, 1], y_test[:, 1])),
    'Predicted': np.concatenate((models[1].predict(x_train), models[1].predict(x_test))),
    'Dataset': ['Train'] * len(y_train) + ['Test'] * len(y_test)
})
plt.figure(figsize=(6, 6))
fontdict = {
    'fontname': 'Times New Roman',
    'fontsize': 20,
    'fontweight': 'bold',  # 或者使用 'heavy', 'light', 'normal', 'ultrabold' 等
    'color': 'black'  # 如果你还想设置字体颜色
}
font = {
    'family': 'Times New Roman',
    'size': 20,
    'weight': 'normal',  # 或者使用 'heavy', 'light', 'normal', 'ultrabold' 等
}

sns.jointplot(data=data2, x='Actual', y='Predicted', kind='scatter', hue='Dataset',
              palette={"Train": colors[1], "Test": "#ff807f"}, height=6, ratio=10)
min_val = min(np.min(data2['Actual']), np.min(data2['Predicted']))
max_val = max(np.max(data2['Actual']), np.max(data2['Predicted']))
plt.plot([min_val, max_val], [min_val, max_val], color='yellow', linestyle='--', linewidth=2, label='Perfect Fit')
plt.xlabel('DFT-calculated Work Function', fontsize=14, fontweight='bold')
plt.ylabel('Predicted Work Function', fontsize=14, fontweight='bold')
# plt.title('Actual vs Predicted Target 2 Values', fontsize=16)
plt.legend(loc='upper left', fontsize=23)  # 设置图例字体大小为 12
plt.xticks(fontsize=22)  # 设置x轴刻度标签的字体大小
plt.yticks(fontsize=22)
plt.show()

