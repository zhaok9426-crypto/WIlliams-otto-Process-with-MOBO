import torch
import numpy as np
import pandas as pd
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

# --- 1. 实验核心配置 ---
n_var = 3
problem = get_problem("zdt1", n_var=n_var)
n_initial = 10
n_iterations = 10  # 迭代次数
batch_size = 2
n_trials = 30      # 设置为30次以匹配你的分析需求
sigmas = [0.0, 0.01, 0.05, 0.10]
bounds = torch.stack([torch.zeros(n_var), torch.ones(n_var)])
ref_point = torch.tensor([1.1, 1.1], dtype=torch.double)
hv_obj = Hypervolume(ref_point=-ref_point)

def get_noisy_data(X, sigma):
    true_obj = torch.tensor(problem.evaluate(X.numpy()), dtype=torch.double)
    obs_obj = true_obj + torch.randn_like(true_obj) * sigma if sigma > 0 else true_obj
    return obs_obj, true_obj

# --- 2. 运行实验逻辑 ---
stats_data = []

for sigma in sigmas:
    for acq_name in ["qEHVI", "qNEHVI"]:
        print(f"正在计算: Sigma={sigma}, Acq={acq_name}...")
        final_hvs = []
        
        for trial in range(n_trials):
            # 初始化数据
            train_x = draw_sobol_samples(bounds=bounds, n=n_initial, q=1).squeeze(1).to(dtype=torch.double)
            train_obj_obs, train_obj_true = get_noisy_data(train_x, sigma)
            
            for i in range(n_iterations):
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
                    acq_func = qNoisyExpectedHypervolumeImprovement(
                        model=model, ref_point=-ref_point, X_baseline=train_x, prune_baseline=True
                    )
                
                candidates, _ = optimize_acqf(
                    acq_func, bounds=bounds, q=batch_size, num_restarts=10, raw_samples=512
                )
                
                new_obs, new_true = get_noisy_data(candidates, sigma)
                train_x = torch.cat([train_x, candidates])
                train_obj_obs = torch.cat([train_obj_obs, new_obs])
                train_obj_true = torch.cat([train_obj_true, new_true])
            
            # 计算该试验结束时的真实 HV
            final_hvs.append(hv_obj.compute(-train_obj_true))
        
        # 统计结果
        final_hvs = np.array(final_hvs)
        stats_data.append({
            "Sigma": sigma,
            "Acq": acq_name,
            "Mean_HV": np.mean(final_hvs),
            "Std_Dev": np.std(final_hvs)
        })

# --- 3. 数据分析与展示 ---
df = pd.DataFrame(stats_data)

# 计算下降幅度 (相对于 Sigma=0 的 Mean_HV)
baseline_qehvi = df[(df['Sigma'] == 0) & (df['Acq'] == 'qEHVI')]['Mean_HV'].values[0]
baseline_qnehvi = df[(df['Sigma'] == 0) & (df['Acq'] == 'qNEHVI')]['Mean_HV'].values[0]

def calc_drop(row):
    baseline = baseline_qehvi if row['Acq'] == 'qEHVI' else baseline_qnehvi
    return f"{((baseline - row['Mean_HV']) / baseline * 100):.2f}%"

df['HV_Drop'] = df.apply(calc_drop, axis=1)

print("\n" + "="*50)
print("HV 比较分析结果表")
print("="*50)
print(df.to_string(index=False))