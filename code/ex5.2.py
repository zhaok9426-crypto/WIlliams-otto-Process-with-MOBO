import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from botorch.models import SingleTaskGP
from botorch.models.transforms import Standardize
from botorch.fit import fit_gpytorch_mll
from botorch.acquisition.multi_objective import qExpectedHypervolumeImprovement
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood
from pymoo.problems import get_problem
from botorch.utils.sampling import draw_sobol_samples
from botorch.utils.multi_objective.box_decompositions.dominated import DominatedPartitioning
from botorch.utils.multi_objective.box_decompositions.non_dominated import FastNondominatedPartitioning
from tqdm import tqdm # 导入进度条库
import time
import warnings

warnings.filterwarnings("ignore")

# --- 1. 经典科研风格配置 ---
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": '--',
    "legend.frameon": True,
    "xtick.direction": "in",
    "ytick.direction": "in"
})

# 实验参数
n_var = 3
problem = get_problem("zdt1", n_var=n_var)
n_initial = 16
n_iterations = 20
batch_size = 4
n_runs = 30  # 建议先设为3进行测试，正式实验再改为30
ref_point = torch.tensor([-1.1, -1.1], dtype=torch.double)
bounds = torch.stack([torch.zeros(n_var), torch.ones(n_var)])

def evaluate_zdt(X):
    return torch.tensor(problem.evaluate(X.numpy()), dtype=torch.double)

def get_hv(objs):
    bd = DominatedPartitioning(ref_point=ref_point, Y=-objs)
    return bd.compute_hypervolume().item()

# --- 2. 带监控的实验循环 ---
all_runs_hv = []

print(f"开始多目标优化实验: {n_runs} Runs | {n_iterations} Iterations")
print("-" * 50)

total_start_time = time.time()

for run in range(n_runs):
    run_start_time = time.time()
    torch.manual_seed(run)
    
    # 初始采样
    train_x = draw_sobol_samples(bounds=bounds, n=n_initial, q=1).squeeze(1).to(dtype=torch.double)
    train_obj = evaluate_zdt(train_x)
    current_hv = get_hv(train_obj)
    current_hv_history = [current_hv]
    
    # 使用 tqdm 创建内层进度条
    pbar = tqdm(range(n_iterations), desc=f"Run {run+1}/{n_runs}", unit="iter")
    
    for i in pbar:
        # 1. 拟合模型
        model = SingleTaskGP(train_x, -train_obj, outcome_transform=Standardize(m=2))
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll)
        
        # 2. 计算非支配分区
        with torch.no_grad():
            partitioning = FastNondominatedPartitioning(
                ref_point=ref_point, 
                Y=model.posterior(train_x).mean
            )
        
        # 3. 实例化采集函数
        acq_func = qExpectedHypervolumeImprovement(
            model=model, 
            ref_point=ref_point, 
            partitioning=partitioning
        )
        
        # 4. 优化采集函数 (略微下调参数以加速，不影响大趋势)
        candidates, _ = optimize_acqf(
            acq_func, 
            bounds=bounds, 
            q=batch_size, 
            num_restarts=8,    # 原为10
            raw_samples=256,   # 原为512，对速度影响较大
            options={"batch_limit": 5, "maxiter": 200}
        )
        
        # 5. 更新数据
        new_obj = evaluate_zdt(candidates)
        train_x = torch.cat([train_x, candidates])
        train_obj = torch.cat([train_obj, new_obj])
        
        # 6. 计算并记录超体积
        current_hv = get_hv(train_obj)
        current_hv_history.append(current_hv)
        
        # 在进度条右侧更新实时信息
        pbar.set_postfix({"HV": f"{current_hv:.4f}", "Total_N": len(train_x)})
        
    all_runs_hv.append(current_hv_history)
    run_duration = time.time() - run_start_time
    print(f"Run {run+1} 完成 | 耗时: {run_duration:.2f}s | 最终 HV: {current_hv:.4f}")

total_duration = time.time() - total_start_time
print("-" * 50)
print(f"所有实验已结束！总耗时: {total_duration/60:.2f} 分钟")

# --- 3. 绘图 ---
hv_matrix = np.array(all_runs_hv)
mean_hv = hv_matrix.mean(axis=0)
std_hv = hv_matrix.std(axis=0)
ci_95 = 1.96 * (std_hv / np.sqrt(n_runs))
iters = np.arange(n_iterations + 1)

plt.figure(figsize=(10, 6), dpi=100)
plt.fill_between(iters, mean_hv - ci_95, mean_hv + ci_95, color='#d62728', alpha=0.2, label='95% Confidence Interval')
plt.plot(iters, mean_hv, color='#d62728', lw=2.5, marker='o', ms=4, label='Mean HV (qEHVI)')

plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True)) 
plt.title(f"Hypervolume Convergence (Avg of {n_runs} Runs)", pad=15)
plt.xlabel("Iterations (Batch Size = 4)", fontsize=13)
plt.ylabel("Hypervolume (HV)", fontsize=13)
plt.xlim(0, n_iterations)
plt.legend(loc='lower right')
plt.tight_layout()
plt.show()