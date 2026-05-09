import torch
import numpy as np
import matplotlib.pyplot as plt
from botorch.models import SingleTaskGP
from botorch.models.transforms import Standardize
from botorch.fit import fit_gpytorch_mll
from botorch.acquisition.multi_objective import qExpectedHypervolumeImprovement, qNoisyExpectedHypervolumeImprovement
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood
from pymoo.problems import get_problem
from botorch.utils.sampling import draw_sobol_samples
from botorch.utils.multi_objective.box_decompositions.non_dominated import FastNondominatedPartitioning
from botorch.utils.multi_objective.hypervolume import Hypervolume
import warnings

warnings.filterwarnings("ignore")

# --- 1. 实验参数配置 ---
n_var = 3
problem = get_problem("zdt1", n_var=n_var)
n_initial = 10
n_iterations = 15
batch_size = 2
n_trials = 3  # 建议实际运行时设为 10+
sigmas = [0.0, 0.01, 0.05, 0.10]
bounds = torch.stack([torch.zeros(n_var), torch.ones(n_var)])
ref_point = torch.tensor([1.1, 1.1], dtype=torch.double)
hv_obj = Hypervolume(ref_point=-ref_point)

def get_noisy_data(X, sigma):
    """获取带噪声的观测值和真实值"""
    true_obj = torch.tensor(problem.evaluate(X.numpy()), dtype=torch.double)
    if sigma > 0:
        noise = torch.randn_like(true_obj) * sigma
        obs_obj = true_obj + noise
    else:
        obs_obj = true_obj
    return obs_obj, true_obj

# --- 2. 核心实验循环 ---
# 结果存储结构: { (sigma, acq_name): [trial_hvs] }
results = {}

for sigma in sigmas:
    for acq_name in ["qEHVI", "qNEHVI"]:
        print(f"\n运行配置: Sigma={sigma}, Acq={acq_name}")
        trial_results = []
        
        for trial in range(n_trials):
            # 初始化
            train_x = draw_sobol_samples(bounds=bounds, n=n_initial, q=1).squeeze(1).to(dtype=torch.double)
            train_obj_obs, train_obj_true = get_noisy_data(train_x, sigma)
            
            hvs = [hv_obj.compute(-train_obj_true)]
            
            for i in range(n_iterations):
                # 拟合 GP 模型 (使用带噪声的观测值)
                # BoTorch 会根据输入方差或自动估计来处理噪声
                model = SingleTaskGP(train_x, -train_obj_obs, outcome_transform=Standardize(m=2))
                mll = ExactMarginalLogLikelihood(model.likelihood, model)
                fit_gpytorch_mll(mll)
                
                if acq_name == "qEHVI":
                    with torch.no_grad():
                        partitioning = FastNondominatedPartitioning(ref_point=-ref_point, Y=-train_obj_obs)
                    acq_func = qExpectedHypervolumeImprovement(
                        model=model, ref_point=-ref_point, partitioning=partitioning
                    )
                else: # qNEHVI
                    # qNEHVI 不需要显式分区，它通过蒙特卡洛采样处理噪声
                    acq_func = qNoisyExpectedHypervolumeImprovement(
                        model=model,
                        ref_point=-ref_point,
                        X_baseline=train_x, # 所有的历史观察点
                        prune_baseline=True # 剪枝以提高效率
                    )
                
                # 优化获取新点
                candidates, _ = optimize_acqf(
                    acq_func, bounds=bounds, q=batch_size, num_restarts=10, raw_samples=512
                )
                
                # 观测新点
                new_obj_obs, new_obj_true = get_noisy_data(candidates, sigma)
                
                # 更新数据集
                train_x = torch.cat([train_x, candidates])
                train_obj_obs = torch.cat([train_obj_obs, new_obj_obs])
                train_obj_true = torch.cat([train_obj_true, new_obj_true])
                
                # 记录基于真值的 HV
                hvs.append(hv_obj.compute(-train_obj_true))
            
            trial_results.append(hvs)
            print(f"  Trial {trial+1} 完成. 最终真实 HV: {hvs[-1]:.4f}")
            
        results[(sigma, acq_name)] = trial_results

# --- 3. 绘图展示 ---
fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
axes = axes.flatten()
evals = np.arange(n_iterations + 1) * batch_size + n_initial

for idx, sigma in enumerate(sigmas):
    ax = axes[idx]
    for acq_name, color in zip(["qEHVI", "qNEHVI"], ["#D55E00", "#0072B2"]):
        data = np.array(results[(sigma, acq_name)])
        mean = np.mean(data, axis=0)
        std = np.std(data, axis=0)
        
        ax.plot(evals, mean, label=f"{acq_name}", color=color, lw=2)
        ax.fill_between(evals, mean-std, mean+std, color=color, alpha=0.15)
    
    ax.set_title(f"Noise Level $\sigma$ = {sigma}")
    ax.set_ylabel("True Hypervolume")
    ax.legend()
    if idx >= 2: ax.set_xlabel("Evaluations")

plt.suptitle("Comparison of qEHVI and qNEHVI under Different Noise Levels", fontsize=16)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()