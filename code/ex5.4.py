import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator  # 用于强制整数坐标轴
from botorch.models import SingleTaskGP, ModelListGP
from gpytorch.mlls import SumMarginalLogLikelihood
from botorch.fit import fit_gpytorch_mll
from botorch.acquisition.multi_objective.analytic import ExpectedHypervolumeImprovement
from botorch.optim import optimize_acqf
from botorch.utils.transforms import unnormalize, normalize
from botorch.utils.multi_objective.pareto import is_non_dominated
from botorch.utils.sampling import draw_sobol_samples
from botorch.utils.multi_objective.box_decompositions.non_dominated import FastNondominatedPartitioning
from botorch.utils.multi_objective.box_decompositions.dominated import DominatedPartitioning
from scipy.spatial.distance import cdist

# 导入 NSGA-II 库
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.optimize import minimize

# 导入过程模型
from William_Otto_process import Williams_Otto_total_waste, Williams_Otto_profit, true_parameter

# --- 1. 科研绘图全局风格配置 ---
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "figure.dpi": 150
})

# --- 2. 参数与评估函数 ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tkwargs = {"dtype": torch.double, "device": device}
bounds = torch.tensor([[3.0, 70.0], [6.0, 100.0]], **tkwargs)
FIXED_REF_POINT = torch.tensor([-3000.0, -800.0], **tkwargs)

n_runs, n_init, n_iters = 10, 8, 20
total_evals = n_init + n_iters

def problem_evaluate(X):
    if isinstance(X, np.ndarray): X = torch.from_numpy(X).to(**tkwargs)
    res = [[Williams_Otto_profit(x.cpu().numpy(), true_parameter), 
            -Williams_Otto_total_waste(x.cpu().numpy(), true_parameter)] for x in X]
    return torch.tensor(res, **tkwargs)

class WilliamsOttoPymoo(Problem):
    def __init__(self):
        super().__init__(n_var=2, n_obj=2, xl=bounds[0].cpu().numpy(), xu=bounds[1].cpu().numpy())
    def _evaluate(self, x, out, *args, **kwargs):
        out["F"] = -problem_evaluate(x).cpu().numpy()

def calculate_metrics_safe(train_y, pareto_true, ref_point):
    mask = is_non_dominated(train_y)
    p_obs = train_y[mask].cpu().numpy()
    p_true = pareto_true.cpu().numpy()
    bd = DominatedPartitioning(ref_point=ref_point, Y=train_y)
    hv = bd.compute_hypervolume().item()
    if len(p_obs) == 0: return [0.0, 1000.0, 1000.0, 0.0]
    dists = cdist(p_obs, p_true, metric='euclidean')
    gd = np.mean(np.min(dists, axis=1))
    igd = np.mean(np.min(dists, axis=0))
    if len(p_obs) > 1:
        d_i = np.min(cdist(p_obs, p_obs, metric='cityblock') + np.eye(len(p_obs))*1e9, axis=1)
        spacing = np.sqrt(np.sum((np.mean(d_i) - d_i)**2) / (len(p_obs)-1))
    else: spacing = 0.0
    return [hv, igd, gd, spacing]

# --- 3. 运行实验 ---
sobol = torch.quasirandom.SobolEngine(dimension=2, scramble=True)
pareto_true = problem_evaluate(unnormalize(sobol.draw(1000).to(**tkwargs), bounds))
pareto_true = pareto_true[is_non_dominated(pareto_true)]

results_mobo = np.zeros((n_runs, n_iters + 1, 4))
results_nsga = np.zeros((n_runs, n_iters + 1, 4))

for run in range(n_runs):
    print(f"Running Trial {run+1}/{n_runs}...")
    init_x = unnormalize(sobol.draw(n_init).to(**tkwargs), bounds)
    init_y = problem_evaluate(init_x)

    # MOBO
    t_x_bo, t_y_bo = init_x.clone(), init_y.clone()
    for i in range(n_iters + 1):
        results_mobo[run, i, :] = calculate_metrics_safe(t_y_bo, pareto_true, FIXED_REF_POINT)
        if i == n_iters: break
        model = ModelListGP(*[SingleTaskGP(normalize(t_x_bo, bounds), t_y_bo[:, j:j+1]) for j in range(2)])
        mll = SumMarginalLogLikelihood(model.likelihood, model); fit_gpytorch_mll(mll)
        with torch.no_grad():
            partitioning = FastNondominatedPartitioning(ref_point=FIXED_REF_POINT, Y=model.posterior(normalize(t_x_bo, bounds)).mean)
        acq = ExpectedHypervolumeImprovement(model=model, ref_point=FIXED_REF_POINT, partitioning=partitioning)
        new_x_rel, _ = optimize_acqf(acq, bounds=torch.tensor([[0.,0.],[1.,1.]], **tkwargs), q=1, num_restarts=5, raw_samples=20)
        new_x = unnormalize(new_x_rel, bounds); new_y = problem_evaluate(new_x)
        t_x_bo = torch.cat([t_x_bo, new_x]); t_y_bo = torch.cat([t_y_bo, new_y])

    # NSGA-II
    problem = WilliamsOttoPymoo()
    algo = NSGA2(pop_size=8, sampling=init_x.cpu().numpy())
    res = minimize(problem, algo, termination=('n_eval', total_evals), save_history=True)
    cumulative_points = list(init_y.cpu().numpy())
    for i in range(n_iters + 1):
        idx = min(i // 2, len(res.history) - 1) # 映射迭代进度
        cumulative_points.extend(-res.history[idx].pop.get("F"))
        results_nsga[run, i, :] = calculate_metrics_safe(torch.tensor(np.array(cumulative_points), **tkwargs), pareto_true, FIXED_REF_POINT)

# --- 4. 统计打印 ---
print("\n" + "="*80)
print(f"{'Metric':<20} | {'MOBO (Mean ± Std)':<25} | {'NSGA-II (Mean ± Std)':<25}")
print("-" * 80)
m_names = ["HV (↑)", "IGD (↓)", "GD (↓)", "Spacing (↓)"]
for idx, name in enumerate(m_names):
    b_m, b_s = np.mean(results_mobo[:,-1,idx]), np.std(results_mobo[:,-1,idx])
    n_m, n_s = np.mean(results_nsga[:,-1,idx]), np.std(results_nsga[:,-1,idx])
    print(f"{name:<20} | {b_m:12.2f} ± {b_s:<10.2f} | {n_m:12.2f} ± {n_s:<10.2f}")

# --- 5. 优化后的绘图 ---
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))

# A. 超体积收敛图
evals = np.arange(n_init, total_evals + 1)
# MOBO Plot
ax[0].plot(evals, np.mean(results_mobo[:,:,0], axis=0), 'o-', color='#1f77b4', label='MOBO-EHVI', markersize=4, markevery=2)
ax[0].fill_between(evals, np.mean(results_mobo[:,:,0], axis=0)-np.std(results_mobo[:,:,0], axis=0), 
                   np.mean(results_mobo[:,:,0], axis=0)+np.std(results_mobo[:,:,0], axis=0), color='#1f77b4', alpha=0.15)
# NSGA-II Plot
ax[0].plot(evals, np.mean(results_nsga[:,:,0], axis=0), 's-', color='#2ca02c', label='NSGA-II', markersize=4, markevery=2)
ax[0].fill_between(evals, np.mean(results_nsga[:,:,0], axis=0)-np.std(results_nsga[:,:,0], axis=0), 
                   np.mean(results_nsga[:,:,0], axis=0)+np.std(results_nsga[:,:,0], axis=0), color='#2ca02c', alpha=0.15)

ax[0].set_xlabel("Number of Function Evaluations")
ax[0].set_ylabel("Hypervolume (HV)")
ax[0].set_title("Hypervolume Convergence Profile")
ax[0].xaxis.set_major_locator(MaxNLocator(integer=True)) # 强制整数坐标
ax[0].legend(loc='lower right', frameon=True)

# B. Pareto 前沿对比图
# 绘制真值前沿
ax[1].scatter(pareto_true[:,0].cpu(), -pareto_true[:,1].cpu(), c='#d6d6d6', s=15, alpha=0.6, label='Approx. True PF')
# 绘制 MOBO
pf_bo = t_y_bo[is_non_dominated(t_y_bo)]
idx_bo = torch.argsort(pf_bo[:, 0])
ax[1].step(pf_bo[idx_bo, 0].cpu(), -pf_bo[idx_bo, 1].cpu(), color='#d62728', marker='o', where='post', label='MOBO Final PF', lw=1.5)
# 绘制 NSGA
nsga_y = torch.tensor(np.array(cumulative_points), **tkwargs)
pf_ns = nsga_y[is_non_dominated(nsga_y)]
idx_ns = torch.argsort(pf_ns[:, 0])
ax[1].step(pf_ns[idx_ns, 0].cpu(), -pf_ns[idx_ns, 1].cpu(), color='#bcbd22', marker='x', where='post', label='NSGA-II Final PF', lw=1.5)

ax[1].set_xlabel("Objective 1: Profit (Maximize)")
ax[1].set_ylabel("Objective 2: Total Waste (Minimize)")
ax[1].set_title("Pareto Front Distribution Comparison")
ax[1].legend(loc='upper right', frameon=True)

plt.tight_layout()
plt.show()