import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.preprocessing import MinMaxScaler
import time
import matplotlib.pyplot as plt
import seaborn as sns


# 改进的DBO优化器类
class EnhancedDBO:
    def __init__(self, n_population=15, max_iter=30, dim=5, lb=None, ub=None):
        self.n_population = n_population
        self.max_iter = max_iter
        self.dim = dim
        self.lb = lb
        self.ub = ub
        self.population = None
        self.fitness_history = []

    def initialize_population(self):
        self.population = np.random.uniform(self.lb, self.ub, (self.n_population, self.dim))
        self.population[:, 0] = np.round(self.population[:, 0])  # 整数处理

    def update_population(self, iter):
        w = 0.9 - 0.5 * iter / self.max_iter  # 动态惯性权重
        for i in range(self.n_population):
            r1, r2 = np.random.rand(2)
            cognitive = r1 * (self.best_pos - self.population[i])
            social = r2 * (self.population[np.random.randint(self.n_population)] - self.population[i])
            new_pos = w * self.population[i] + cognitive + social
            new_pos = np.clip(new_pos, self.lb, self.ub)
            new_pos[0] = np.round(new_pos[0])  # 保持max_depth为整数
            self.population[i] = new_pos

    def optimize(self, objective_func):
        self.initialize_population()
        self.best_pos = None
        self.best_fitness = float('inf')
        self.fitness_history = []

        for iter in range(self.max_iter):
            current_fitness = [objective_func(ind) for ind in self.population]

            min_idx = np.argmin(current_fitness)
            if current_fitness[min_idx] < self.best_fitness:
                self.best_fitness = current_fitness[min_idx]
                self.best_pos = self.population[min_idx].copy()

            self.update_population(iter)
            self.fitness_history.append(self.best_fitness)

        return {
            'max_depth': int(self.best_pos[0]),
            'eta': self.best_pos[1],
            'subsample': self.best_pos[2],
            'colsample_bytree': self.best_pos[3],
        }


# 实验参数设置
population_sizes = range(10, 101, 10)  # 10-100，间隔10
max_iterations = range(1, 16)  # 1-15

# 结果记录数据结构
results = {
    'population': [],
    'iterations': [],
    'best_fitness': [],
    'training_time': [],
    'final_r2': [],
    'params': []
}

# 固定参数范围
param_bounds = np.array([
    [3, 10],  # max_depth
    [0.01, 0.3],  # eta
    [0.5, 1.0],  # subsample
    [0.5, 1.0],  # colsample_bytree
])

# 加载数据
data = pd.read_excel("D:\excel\\001.xlsx")
data = data.drop(data.index[0])
X = data.iloc[:, :-1].values
Y = data.iloc[:, -1:].values
x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=95)
scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)


# 目标函数（以第一个目标变量为例）
def create_objective(target_index=0):
    def objective(params):
        params_dict = {
            'max_depth': int(params[0]),
            'eta': params[1],
            'subsample': params[2],
            'colsample_bytree': params[3],
            'objective': 'reg:squaredlogerror',
            'seed':121,
            'eval_metric': 'rmse',
        }

        dtrain = xgb.DMatrix(x_train, label=y_train[:, target_index])
        eval_result = {}
        xgb.train(
            params_dict,
            dtrain,
            num_boost_round=100,
            evals=[(dtrain, 'train')],
            early_stopping_rounds=10,
            verbose_eval=False,
            evals_result=eval_result
        )
        return eval_result['train']['rmse'][-1]

    return objective


# 参数搜索实验
for pop_size in population_sizes:
    for max_iter in max_iterations:
        print(f"\nRunning experiment: Population={pop_size}, Iterations={max_iter}")

        start_time = time.time()

        # 初始化优化器
        dbo = EnhancedDBO(
            n_population=pop_size,
            max_iter=max_iter,
            dim=4,
            lb=param_bounds[:, 0],
            ub=param_bounds[:, 1]
        )

        # 运行优化
        best_params = dbo.optimize(create_objective(0))

        # 训练最终模型
        model = xgb.XGBRegressor(
            max_depth=best_params['max_depth'],
            learning_rate=best_params['eta'],
            subsample=best_params['subsample'],
            colsample_bytree=best_params['colsample_bytree'],
        )
        model.fit(x_train, y_train[:, 0])

        # 记录结果
        results['population'].append(pop_size)
        results['iterations'].append(max_iter)
        results['best_fitness'].append(dbo.best_fitness)
        results['training_time'].append(time.time() - start_time)
        results['final_r2'].append(r2_score(y_test[:, 0], model.predict(x_test)))
        results['params'].append(best_params)

        print(f"Completed in {results['training_time'][-1]:.2f}s, R2: {results['final_r2'][-1]:.4f}")

# 转换为DataFrame便于分析
results_df = pd.DataFrame(results)

# 结果可视化
plt.figure(figsize=(15, 6))

# 热力图显示R2分数
plt.subplot(1, 2, 1)
heatmap_data = results_df.pivot("population", "iterations", "final_r2")
sns.heatmap(heatmap_data, annot=True, fmt=".3f", cmap="YlGnBu")
plt.title("R2 Score Heatmap")
plt.xlabel("Iterations")
plt.ylabel("Population Size")

# 收敛速度分析
plt.subplot(1, 2, 2)
for pop in population_sizes:
    subset = results_df[results_df['population'] == pop]
    plt.plot(subset['iterations'], subset['best_fitness'], label=f'Pop={pop}')
plt.title("Fitness Convergence")
plt.xlabel("Iterations")
plt.ylabel("Best Fitness")
plt.legend()
plt.tight_layout()
plt.show()

# 输出最佳参数组合
best_idx = results_df['final_r2'].idxmax()
print("\nBest Parameter Combination:")
print(f"Population: {results_df.loc[best_idx, 'population']}")
print(f"Iterations: {results_df.loc[best_idx, 'iterations']}")
print(f"Achieved R2: {results_df.loc[best_idx, 'final_r2']:.4f}")
print("Optimized Parameters:")
print(results_df.loc[best_idx, 'params'])