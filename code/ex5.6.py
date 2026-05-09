import torch
import numpy as np
import matplotlib.pyplot as plt
from botorch.models import SingleTaskGP
from botorch.models.transforms import Standardize
from botorch.fit import fit_gpytorch_mll
from botorch.acquisition.multi_objective import qExpectedHypervolumeImprovement
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood
from pymoo.problems import get_problem
from botorch.utils.sampling import draw_sobol_samples
from botorch.utils.multi_objective.box_decompositions.non_dominated import FastNondominatedPartitioning
from botorch.utils.multi_objective.hypervolume import Hypervolume
from scipy.stats import qmc
import warnings

warnings.filterwarnings("ignore")

# --- 1. 配置 ---
n_var = 3
problem = get_problem("zdt1", n_var=n_var)
n_initial = 10
n_iterations = 15
batch_size = 2
n_trials = 3 
bounds = torch.stack([torch.zeros(n_var), torch.ones(n_var)])

# ZDT1 理论参考点通常设为 [1.1, 1.1]
# 为了保险，我们用计算时的“偏移法”
ref_point = torch.tensor([1.1, 1.1], dtype=torch.double)

def evaluate_zdt(X):
    return torch.tensor(problem.evaluate(X.numpy()), dtype=torch.double)

def get_initial_points(strategy, n_pts):
    if strategy == "Sobol":
        return draw_sobol_samples(bounds=bounds, n=n_pts, q=1).squeeze(1).to(dtype=torch.double)
    sampler = qmc.LatinHypercube(d=n_var)
    return torch.tensor(sampler.random(n=n_pts), dtype=torch.double)

# --- 2. 核心实验循环 ---
strategies = ["Random", "LHS", "Sobol"]
all_results = {s: [] for s in strategies}

for strategy in strategies:
    print(f"\n正在运行策略: {strategy}")
    for trial in range(n_trials):
        train_x = get_initial_points(strategy, n_initial)
        train_obj = evaluate_zdt(train_x)
        
        trial_hv = []
        
        # 【核心修正】：使用独立的计算器，并确保输入是“翻转”过的
        # BoTorch 的 HV 计算逻辑：计算 (-train_obj) 能够盖过 (-ref_point) 的体积
        hv_obj = Hypervolume(ref_point=-ref_point)

        for i in range(n_iterations + 1):
            # 计算当前超体积：必须传 (-train_obj)
            # 这表示在最大化空间中，我们的点比 [-1.1, -1.1] 大多少
            current_hv = hv_obj.compute(-train_obj)
            trial_hv.append(current_hv)
            
            if i < n_iterations:
                # 拟合 GP 模型 (目标取负，转为最大化)
                model = SingleTaskGP(train_x, -train_obj, outcome_transform=Standardize(m=2))
                mll = ExactMarginalLogLikelihood(model.likelihood, model)
                fit_gpytorch_mll(mll)
                
                # 寻找非支配分区
                with torch.no_grad():
                    partitioning = FastNondominatedPartitioning(ref_point=-ref_point, Y=-train_obj)
                
                # 采集函数
                acq_func = qExpectedHypervolumeImprovement(
                    model=model, ref_point=-ref_point, partitioning=partitioning
                )
                
                # 优化获取新点
                candidates, _ = optimize_acqf(
                    acq_func, bounds=bounds, q=batch_size, num_restarts=10, raw_samples=512
                )
                
                new_obj = evaluate_zdt(candidates)
                train_x = torch.cat([train_x, candidates])
                train_obj = torch.cat([train_obj, new_obj])
        
        print(f"  Trial {trial+1} 完成，最终 HV: {trial_hv[-1]:.4f}")
        all_results[strategy].append(trial_hv)

# --- 3. 绘图 ---
plt.figure(figsize=(10, 6))
colors = {"Random": "#E69F00", "LHS": "#56B4E9", "Sobol": "#009E73"}
evals = np.arange(n_iterations + 1) * batch_size + n_initial

for strategy, data in all_results.items():
    arr = np.array(data)
    mean = np.mean(arr, axis=0)
    std = np.std(arr, axis=0)
    plt.plot(evals, mean, label=f"{strategy}-qEHVI", color=colors[strategy], lw=2)
    plt.fill_between(evals, mean-std, mean+std, color=colors[strategy], alpha=0.2)

plt.xlabel("Number of Function Evaluations")
plt.ylabel("Hypervolume (HV)")
plt.title("Figure 5.7: Multi-Objective BO Convergence")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()