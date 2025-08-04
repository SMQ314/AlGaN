import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error
import xgboost as xgb
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import MinMaxScaler



data1 = pd.read_excel("D:\excel\ML+DFT碱金属吸附AlGaN\\001xiu.xlsx")
data1 = data1.drop(data1.index[0])
data2 = data1.values
feature_names = data1.columns[:-2].tolist()
X = data2[:, :-2]
Y = data2[:, -2:]
X1 = data2[:, :-2]
Y1 = data2[:, -2:]
scaler = MinMaxScaler()#归一化
X1 = scaler.fit_transform(X)
# 将归一化后的数据转换为DataFrame
X_df = pd.DataFrame(X1, columns=feature_names)
x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=95)
scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)
# 将归一化后的数据转换为DataFrame以便查看
x_train_df = pd.DataFrame(x_train, columns=feature_names)
x_test_df = pd.DataFrame(x_test, columns=feature_names)
print("归一化后的训练集前五行:")
print(x_train_df.head())
print("\n归一化后的测试集前五行:")
print(x_test_df.head())
print("---------------------finished----------------------")






n_targets = y_train.shape[1]
models = []
# 为每个目标变量定义不同的超参数
params_list = [
    {
        'objective': 'reg:squarederror',
        'max_depth': 5,
        'booster': 'dart',
        'eta': 0.2,
        'subsample': 1,
        'colsample_bytree': 0.5,
        'seed': 54
    },
    {
        'objective': 'reg:squaredlogerror',
        'max_depth': 7,
        'booster': 'dart',
        'eta': 0.151,
        'subsample': 1,
        'colsample_bytree':0.513,
        'seed':121
    }
]

# 训练模型并计算损失squaredlogerror np.float64(0.27482663331611396), 'gamma': np.float64(0.00560916020009275), 'learning_rate': np.float64(0.04379500353323288), 'max_depth': np.int64(1), 'n_estimators': np.int64(3), 'subsample': np.float64(0.8263671614391952)}
# 训练集评价指标:
models = []
y_train_preds = []
y_test_preds = []
losses = {
    'r2': [],
    'mean_squared_error': [],
    'mean_absolute_error': []
}

for i in range(y_train.shape[1]):
    dtrain = xgb.DMatrix(x_train, label=y_train[:, i])
    dtest = xgb.DMatrix(x_test, label=y_test[:, i])
    params = params_list[i]
    model = xgb.train(params, dtrain, num_boost_round=100)
    models.append(model)

    # 预测训练集和测试集
    y_train_pred = model.predict(dtrain)
    y_test_pred = model.predict(dtest)
    y_train_preds.append(y_train_pred)
    y_test_preds.append(y_test_pred)
    # 计算训练集和测试集的损失函数
    for y_true, y_pred, name in [(y_train[:, i], y_train_pred, "Train"), (y_test[:, i], y_test_pred, "Test")]:
        r2 = r2_score(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)

        losses['r2'].append((r2, name))
        losses['mean_squared_error'].append((mse, name))
        losses['mean_absolute_error'].append((mae, name))

        print(f"Target {i + 1} - {name}:")
        print(f"R2: {r2}")
        print(f"Mean Squared Error: {mse}")
        print(f"Root Mean Squared Error: {np.sqrt(mse)}")
        print(f"Mean Absolute Error: {mae}")
        print("---------------------finished----------------------")
'''
import shap
explainer = shap.TreeExplainer(models[0])
shap_values = explainer.shap_values(x_train)
shap.summary_plot(shap_values, x_train, feature_names=feature_names,plot_size=0.3)
explainer = shap.TreeExplainer(models[1])
shap_values = explainer.shap_values(x_train)
shap.summary_plot(shap_values, x_train, feature_names=feature_names,plot_size=0.3)
'''


# 绘制带边际分布的散点密度图
sns.set(style="whitegrid")
colors = ['#2da7e2', '#a5aaa3']
# 第一个目标
data1 = pd.DataFrame({
    'Actual': np.concatenate((y_train[:, 0], y_test[:, 0])),
    'Predicted': np.concatenate((models[0].predict(dtrain), models[0].predict(dtest))),
    'Dataset': ['Train'] * len(y_train) + ['Test'] * len(y_test)
})
fontdict = {
    'fontname': 'Times New Roman',
    'fontsize': 20,
    'fontweight': 'bold',  # 或者使用 'heavy', 'light', 'normal', 'ultrabold' 等
    'color': 'black'  # 如果你还想设置字体颜色
}
font = {
    'family': 'Times New Roman',
    'size': 15,
    'weight': 'normal',  # 或者使用 'heavy', 'light', 'normal', 'ultrabold' 等
}
sns.jointplot(data=data1, x='Actual', y='Predicted', kind='scatter', hue='Dataset',
              palette={"Train": colors[0], "Test": "#ff807f"}, height=6, ratio=10)
min_val = min(np.min(data1['Actual']), np.min(data1['Predicted']))
max_val = max(np.max(data1['Actual']), np.max(data1['Predicted']))
plt.plot([min_val, max_val], [min_val, max_val], color='yellow', linestyle='--', linewidth=2, label='Perfect Fit')
plt.xlabel('DFT-calculated Adsorption Energy', fontdict)
plt.ylabel('Predicted Adsorption Energy', fontdict)
plt.xticks(fontproperties=font)
plt.yticks(fontproperties=font)

plt.xticks(fontsize=22)  # 设置x轴刻度标签的字体大小
plt.yticks(fontsize=22)
#plt.title('Actual vs Predicted Target 1 Values', fontsize=16)
plt.legend(loc='upper left',prop={'size': 23, 'family': 'Times New Roman'})
plt.xticks(np.arange(-2, -0.4, 0.3))
plt.yticks(np.arange(-2, -0.4, 0.3))
plt.show()
# 第二个目标
data2 = pd.DataFrame({
    'Actual': np.concatenate((y_train[:, 1], y_test[:, 1])),
    'Predicted': np.concatenate((models[1].predict(dtrain), models[1].predict(dtest))),
    'Dataset': ['Train'] * len(y_train) + ['Test'] * len(y_test)
})
sns.jointplot(data=data2, x='Actual', y='Predicted', kind='scatter', hue='Dataset',
              palette={"Train": colors[1], "Test": "#ff807f"}, height=6, ratio=10)
min_val = min(np.min(data2['Actual']), np.min(data2['Predicted']))
max_val = max(np.max(data2['Actual']), np.max(data2['Predicted']))

plt.plot([min_val, max_val], [min_val, max_val], color='yellow', linestyle='--', linewidth=2, label='Perfect Fit')
plt.xlabel('DFT-calculated Work Function', fontdict)
plt.ylabel('Predicted Work Function', fontdict)
plt.xticks(fontproperties=font)
plt.yticks(fontproperties=font)
#plt.title('Actual vs Predicted Target 2 Values', fontsize=16)
plt.xticks(fontsize=22)  # 设置x轴刻度标签的字体大小
plt.yticks(fontsize=22)
#plt.title('Actual vs Predicted Target 1 Values', fontsize=16)
plt.legend(loc='upper left',prop={'size': 23, 'family': 'Times New Roman'})

plt.show()

#不带边际分布的散点图
'''sns.set(style="whitegrid")
plt.figure(figsize=(12, 6))
colors = ['blue', 'green']  # 颜色列表，用于区分不同的目标
for i, model in enumerate(models):
    dtrain = xgb.DMatrix(x_train, label=y_train[:, i])
    dtest = xgb.DMatrix(x_test, label=y_test[:, i])
    y_train_pred = model.predict(dtrain)
    y_test_pred = model.predict(dtest)
    plt.subplot(1, 2, i + 1)
    plt.scatter(y_train[:, i], y_train_pred, alpha=0.7, c=colors[i], edgecolor='k', s=50, label='Train')
    plt.scatter(y_test[:, i], y_test_pred, alpha=0.7, c='red', edgecolor='k', s=50, label='Test')
    plt.plot([min(y_test[:, i]), max(y_test[:, i])],
             [min(y_test[:, i]), max(y_test[:, i])],
             color='yellow', linestyle='--', linewidth=2, label='Perfect Fit')
    plt.xlabel('Actual Target Value', fontsize=14, fontweight='bold')
    plt.ylabel('Predicted Target Value', fontsize=14, fontweight='bold')
    plt.title(f'Actual vs Predicted Target {i + 1} Values', fontsize=16)
    plt.legend()
plt.tight_layout()
plt.show()'''

#特征重要性
#feature_names = data1.columns[:-2]  # 假设最后两列是目标变量
# 获取第一个模型的特征重要性
sns.set(style="whitegrid")
fig, axs = plt.subplots(1, 2, figsize=(12, 6))
# 获取并绘制第一个模型的特征重要性
importance_1 = models[0].get_score(importance_type='weight')
sorted_importance_1 = sorted(importance_1.items(), key=lambda item: item[1], reverse=True)
features_1 = [feature_names[int(f[0][1:])] for f in sorted_importance_1[:]]
importances_1 = [f[1] for f in sorted_importance_1[:]]
# 使用渐变色绘制第一个模型的特征重要性
colors_1 = plt.cm.Purples_r(np.linspace(0, 1, len(importances_1)))

axs[0].bar(features_1, importances_1, color=colors_1)
axs[0].set_title('Feature Importance for Target 1', fontsize=20, fontweight='bold')
axs[0].set_xlabel('Importance', fontsize=20)
axs[0].set_ylabel('Features', fontsize=20)
axs[0].set_xticklabels(
    axs[0].get_xticklabels(),
    rotation=45,          # 倾斜 45 度
    ha='right',           # 标签右对齐
    fontsize=10           # 设置字体大小
)
#axs[0].tick_params(axis='x', which='major', pad=10)
# 获取并绘制第二个模型的特征重要性
importance_2 = models[1].get_score(importance_type='weight')
sorted_importance_2 = sorted(importance_2.items(), key=lambda item: item[1], reverse=True)
features_2 = [feature_names[int(f[0][1:])] for f in sorted_importance_2[:]]
importances_2 = [f[1] for f in sorted_importance_2[:]]
# 使用渐变色绘制第二个模型的特征重要性
colors_2 = plt.cm.Blues_r(np.linspace(0, 1, len(importances_2)))
axs[1].bar(features_2, importances_2, color=colors_2)
axs[1].set_title('Feature Importance for Target 2', fontsize=20, fontweight='bold')
axs[1].set_xlabel('Importance', fontsize=20)
axs[1].set_ylabel('Features', fontsize=20)
axs[1].set_xticklabels(features_2, rotation=15,fontsize=9)
plt.tight_layout()
plt.show()
df_importance_1 = pd.DataFrame({'Feature': features_1, 'Importance': importances_1})
df_importance_2 = pd.DataFrame({'Feature': features_2, 'Importance': importances_2})
output_file_path1 = "D:\excel\\feature_importance1.csv"
output_file_path2 = "D:\excel\\feature_importance2.csv"
df_importance_1.to_csv(output_file_path1, index=False, mode='w')
df_importance_2.to_csv(output_file_path2, index=False, mode='a', header=False)
print("Feature importance for Target 1:")
print(df_importance_1)
print("\nFeature importance for Target 2:")
print(df_importance_2)
'''
from sklearn.inspection import PartialDependenceDisplay
sns.set_style("darkgrid")
selected_features_model1 = ['x','I_1_average']
selected_features_model2 = ['I_1_sum', 'x', 'm_a_average']
# 绘制特定特征的部分依赖图的函数
def plot_selected_features_partial_dependence(model, X_df, selected_features, layout):
    # 创建图形对象并设置大小
    figsize_width = 3 * layout[1]
    figsize_height = 3 * layout[0]
    fig, axs = plt.subplots(layout[0], layout[1], figsize=(figsize_width, figsize_height))
    axs = axs.flatten()  # 将axs数组展平，方便迭代

    for ax, feature in zip(axs, selected_features):
        ax.set_aspect('equal')  # 确保子图是正方形
        display = PartialDependenceDisplay.from_estimator(
            model,
            X_df,
            features=[feature],
            ax=ax,
            kind='both',
            centered=True,
            subsample=100,
            grid_resolution=50,
            pd_line_kw={
                'color': '#ee1d21',  # 设置 PD 线的颜色
                'linewidth': 2,  # 设置 PD 线的粗细
            },
        ice_lines_kw = {
            'color': 'black',  # 设置 ice线的颜色
            'linewidth': 1,  # 设置 ice 线的粗细
        }
        )

        ax.set_xlabel(feature, fontsize=28)  # 设置 x 轴标签
        ax.set_ylabel('Partial Dependence', fontsize=28)  # 设置 y 轴标签
        ax.tick_params(axis='both', labelsize=28)  # 设置刻度字体大小
    # 调整子图之间的间距
    fig.tight_layout(w_pad=0.6, h_pad=2)
    plt.show()

# 调用函数绘制模型的特定特征的部分依赖图
plot_selected_features_partial_dependence(models[0], X_df, selected_features_model1,
                                          layout=(1, len(selected_features_model1)))
plot_selected_features_partial_dependence(models[1], X_df, selected_features_model2,  layout=(3, 3))
'''

'''sns.set(style="whitegrid")
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
xgb.plot_importance(models[0], ax=plt.gca(), importance_type='weight', max_num_features=19,
                    color='#1f77b4')  # 使用深蓝色
plt.title('Feature Importance for Target 1', fontsize=20, fontweight='bold')
plt.xlabel('Importance', fontsize=20)
plt.ylabel('Features', fontsize=20)
plt.xticks(rotation=45)
plt.subplot(1, 2, 2)
xgb.plot_importance(models[1], ax=plt.gca(), importance_type='weight', max_num_features=10,
                    color='#1f77b4')
plt.title('Feature Importance for Target 2', fontsize=20, fontweight='bold')
plt.xlabel('Importance', fontsize=20)
plt.ylabel('Features', fontsize=20)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()'''
'''
#回归预测图
X_test_index = np.arange(1, len(x_test) + 1, 1)
plt.figure(figsize=(8, 8))
for i in range(len(models)):
    ax = plt.subplot(2, 1, i + 1)  # 创建子图
    ax.spines["top"].set_linewidth(2)
    ax.spines["bottom"].set_linewidth(2)
    ax.spines["left"].set_linewidth(2)
    ax.spines["right"].set_linewidth(2)
    plt.xticks(fontsize=20, fontweight='semibold')
    plt.yticks(fontsize=20, fontweight='semibold')
    plt.plot(X_test_index, y_test[:, i], marker='*', linestyle='-', color='#B54764', label="True", linewidth=1.5, markersize=8)
    plt.plot(X_test_index, y_test_preds[i], marker='o', linestyle='-', color='#8074C8', markeredgecolor="#8074C8", markerfacecolor=(0, 0, 0, 0), label="Prediction", linewidth=1.5, markersize=8)
    plt.xlabel("Sample Numbers", fontweight='semibold', fontname='Times New Roman', fontsize=28)
    plt.ylabel(f"Target {i+1}", fontweight='semibold', fontname='Times New Roman', fontsize=28)
    plt.title(f"RF for Target {i+1}", fontweight='semibold', fontname='Times New Roman', fontsize=28)
    legend = plt.legend()
    for text in legend.get_texts():
        text.set_fontweight("semibold")
        text.set_fontname("Times New Roman")
        text.set_fontsize("18")
plt.tight_layout()
plt.show()
'''
#预测数据
'''
new_data = pd.read_excel("D:\\excel\\0.125.xlsx")
x_val = new_data.iloc[:,:-2].values
x_val = scaler.transform(x_val)
dtest = xgb.DMatrix(x_val)
y_pred_ads = models[0].predict(dtest)
y_pred_wf = models[1].predict(dtest)
new_data['Predicted_adsorption'] = y_pred_ads
new_data['Predicted_work_function'] = y_pred_wf
new_data.to_excel("D:\\excel\\0.375prediction111.xlsx", index=False)
'''














'''from sklearn.model_selection import GridSearchCV
import xgboost as xgb
# 定义超参数的网格
param_grid = {
    'max_depth': [3, 4, 5, 6, 7],
    'learning_rate': [0.01, 0.05, 0.1,0.2,0.3],
    'n_estimators': [50,100, 200],
    'subsample': [0.6,0.7, 0.8, 0.9,1],
    'colsample_bytree': [0.6, 0.7, 0.8],
    'gamma': [0, 0.1, 0.2]
}

# 为每个目标量设置XGBRegressor
xgb_Regressors = [xgb.XGBRegressor(objective='reg:squarederror', use_label_encoder=False) for _ in range(n_targets)]
# 为每个目标量运行网格搜索
for i in range(n_targets):
    # 包装XGBRegressor以使用GridSearchCV
    grid_search = GridSearchCV(estimator=xgb_Regressors[i], param_grid=param_grid, cv=5,
                               scoring='neg_mean_squared_error', verbose=1)
    # 训练模型并找到最佳参数
    grid_search.fit(x_train, y_train[:, i])
    # 打印最佳参数
    print(f'Target {i + 1} - Best parameters found: {grid_search.best_params_}')
    print(f'Target {i + 1} - Best score: {grid_search.best_score_}')
    print("---------------------finished----------------------")'''
# ========================= 学习曲线（横轴=百分比，纵轴=MSE） =========================
from sklearn.model_selection import learning_curve
import matplotlib.pyplot as plt

def plot_learning_curve_pct(est, X, y, title, ax):
    train_sizes, train_scores, val_scores = learning_curve(
        est, X, y,
        train_sizes=np.linspace(0.1, 1.0, 10),
        cv=5,
        scoring='neg_mean_squared_error',
        n_jobs=-1
    )
    train_mse = -train_scores.mean(axis=1)
    val_mse   = -val_scores.mean(axis=1)
    pct = 100 * train_sizes / X.shape[0]

    ax.plot(pct, train_mse, 'o-', label='Train MSE')
    ax.plot(pct, val_mse,   'o-', label='CV MSE')
    ax.set_title(title, fontsize=20, fontweight='bold')
    ax.set_xlabel('Training data percentage (%)', fontsize=16)
    ax.set_ylabel('MSE', fontsize=16)
    ax.tick_params(axis='both', labelsize=14)
    ax.legend(fontsize=14)
    ax.grid(True)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

plot_learning_curve_pct(
    xgb.XGBRegressor(**params_list[0], n_estimators=100),
    x_train, y_train[:, 0],
    'Learning Curve – Adsorption Energy', axes[0]
)

plot_learning_curve_pct(
    xgb.XGBRegressor(**params_list[1], n_estimators=100),
    x_train, y_train[:, 1],
    'Learning Curve – Work Function', axes[1]
)

plt.tight_layout()
plt.show()