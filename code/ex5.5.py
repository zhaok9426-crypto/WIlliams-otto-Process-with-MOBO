import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from botorch.models import SingleTaskGP, ModelListGP
from gpytorch.mlls import SumMarginalLogLikelihood
from botorch.fit import fit_gpytorch_mll
from botorch.acquisition.multi_objective.analytic import ExpectedHypervolumeImprovement
from botorch.optim import optimize_acqf
from botorch.utils.transforms import unnormalize, normalize
from botorch.utils.multi_objective.pareto import is_non_dominated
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

# --- 2. 参数与评估函数（2个决策变量，匹配模型）---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tkwargs = {"dtype": torch.double, "device": device}

# 2个决策变量的边界 [下限, 上限]
# 根据模型: u = [F_B, T_R]
bounds = torch.tensor([
    [70.0, 80.0],   # 下限: F_B=70, T_R=80
    [100.0, 100.0]  # 上限: F_B=100, T_R=100
], **tkwargs)

FIXED_REF_POINT = torch.tensor([-3000.0, -800.0], **tkwargs)

n_runs, n_init, n_iters = 10, 8, 20
total_evals = n_init + n_iters

def problem_evaluate(X):
    """评估2个决策变量"""
    if isinstance(X, np.ndarray): 
        X = torch.from_numpy(X).to(**tkwargs)
    res = []
    for x in X:
        x_np = x.cpu().numpy()
        profit = Williams_Otto_profit(x_np, true_parameter)
        waste = -Williams_Otto_total_waste(x_np, true_parameter)  # 取负因为要最大化负废物
        res.append([profit, waste])
    return torch.tensor(res, **tkwargs)

class WilliamsOttoPymoo(Problem):
    def __init__(self):
        super().__init__(
            n_var=2, 
            n_obj=2, 
            xl=bounds[0].cpu().numpy(), 
            xu=bounds[1].cpu().numpy()
        )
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

# 用于存储最后一次运行的详细结果
last_run_mobo_x = None
last_run_mobo_y = None
last_res = None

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
        mll = SumMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll)
        with torch.no_grad():
            partitioning = FastNondominatedPartitioning(ref_point=FIXED_REF_POINT, Y=model.posterior(normalize(t_x_bo, bounds)).mean)
        acq = ExpectedHypervolumeImprovement(model=model, ref_point=FIXED_REF_POINT, partitioning=partitioning)
        new_x_rel, _ = optimize_acqf(acq, bounds=torch.tensor([[0.,0.],[1.,1.]], **tkwargs), q=1, num_restarts=5, raw_samples=20)
        new_x = unnormalize(new_x_rel, bounds)
        new_y = problem_evaluate(new_x)
        t_x_bo = torch.cat([t_x_bo, new_x])
        t_y_bo = torch.cat([t_y_bo, new_y])

    # NSGA-II
    problem = WilliamsOttoPymoo()
    algo = NSGA2(pop_size=8, sampling=init_x.cpu().numpy())
    res = minimize(problem, algo, termination=('n_eval', total_evals), save_history=True)
    cumulative_points = list(init_y.cpu().numpy())
    for i in range(n_iters + 1):
        idx = min(i // 2, len(res.history) - 1)
        cumulative_points.extend(-res.history[idx].pop.get("F"))
        results_nsga[run, i, :] = calculate_metrics_safe(torch.tensor(np.array(cumulative_points), **tkwargs), pareto_true, FIXED_REF_POINT)
    
    # 保存最后一次运行的详细结果
    if run == n_runs - 1:
        last_run_mobo_x = t_x_bo.clone()
        last_run_mobo_y = t_y_bo.clone()
        last_res = res

# --- 4. 统计打印 ---
print("\n" + "="*80)
print(f"{'Metric':<20} | {'MOBO (Mean ± Std)':<25} | {'NSGA-II (Mean ± Std)':<25}")
print("-" * 80)
m_names = ["HV (↑)", "IGD (↓)", "GD (↓)", "Spacing (↓)"]
for idx, name in enumerate(m_names):
    b_m, b_s = np.mean(results_mobo[:,-1,idx]), np.std(results_mobo[:,-1,idx])
    n_m, n_s = np.mean(results_nsga[:,-1,idx]), np.std(results_nsga[:,-1,idx])
    print(f"{name:<20} | {b_m:12.2f} ± {b_s:<10.2f} | {n_m:12.2f} ± {n_s:<10.2f}")

# --- 5. 绘图 ---
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))

# A. 超体积收敛图
evals = np.arange(n_init, total_evals + 1)
ax[0].plot(evals, np.mean(results_mobo[:,:,0], axis=0), 'o-', color='#1f77b4', label='MOBO-EHVI', markersize=4, markevery=2)
ax[0].fill_between(evals, np.mean(results_mobo[:,:,0], axis=0)-np.std(results_mobo[:,:,0], axis=0), 
                   np.mean(results_mobo[:,:,0], axis=0)+np.std(results_mobo[:,:,0], axis=0), color='#1f77b4', alpha=0.15)
ax[0].plot(evals, np.mean(results_nsga[:,:,0], axis=0), 's-', color='#2ca02c', label='NSGA-II', markersize=4, markevery=2)
ax[0].fill_between(evals, np.mean(results_nsga[:,:,0], axis=0)-np.std(results_nsga[:,:,0], axis=0), 
                   np.mean(results_nsga[:,:,0], axis=0)+np.std(results_nsga[:,:,0], axis=0), color='#2ca02c', alpha=0.15)

ax[0].set_xlabel("Number of Function Evaluations")
ax[0].set_ylabel("Hypervolume (HV)")
ax[0].set_title("Hypervolume Convergence Profile")
ax[0].xaxis.set_major_locator(MaxNLocator(integer=True))
ax[0].legend(loc='lower right', frameon=True)

# B. 帕累托前沿对比图
ax[1].scatter(pareto_true[:,0].cpu(), -pareto_true[:,1].cpu(), c='#d6d6d6', s=15, alpha=0.6, label='Approx. True PF')

# MOBO
pf_bo = last_run_mobo_y[is_non_dominated(last_run_mobo_y)]
idx_bo = torch.argsort(pf_bo[:, 0])
ax[1].plot(pf_bo[idx_bo, 0].cpu(), -pf_bo[idx_bo, 1].cpu(), 'o-', color='#d62728', label='MOBO Final PF', lw=1.5, markersize=4)

# NSGA-II
last_gen = last_res.history[-1]
nsga_y_final = -last_gen.pop.get("F")
nsga_y_final_tensor = torch.tensor(nsga_y_final, **tkwargs)
pf_ns = nsga_y_final_tensor[is_non_dominated(nsga_y_final_tensor)]
idx_ns = torch.argsort(pf_ns[:, 0])
ax[1].plot(pf_ns[idx_ns, 0].cpu(), -pf_ns[idx_ns, 1].cpu(), 's-', color='#bcbd22', label='NSGA-II Final PF', lw=1.5, markersize=4)

ax[1].set_xlabel("Profit (Maximize)")
ax[1].set_ylabel("Total Waste (Minimize)")
ax[1].set_title("Pareto Front Comparison")
ax[1].legend(loc='upper right', frameon=True)

plt.tight_layout()
plt.show()

# --- 6. 提取典型解 ---
print("\n" + "="*80)
print("典型帕累托前沿解分析")
print("="*80)

# 提取MOBO的帕累托前沿
pareto_mobo = last_run_mobo_y[is_non_dominated(last_run_mobo_y)]
pareto_mobo = pareto_mobo[torch.argsort(pareto_mobo[:, 0])]

print(f"MOBO帕累托前沿包含 {len(pareto_mobo)} 个非支配解")

if len(pareto_mobo) >= 2:
    high_profit_mobo = pareto_mobo[torch.argmax(pareto_mobo[:, 0])]
    low_waste_mobo = pareto_mobo[torch.argmin(pareto_mobo[:, 1])]
    
    if torch.allclose(high_profit_mobo, low_waste_mobo, rtol=1e-4, atol=1e-4):
        print("警告：高利润解与低废物解重合，尝试寻找次优解...")
        sorted_by_profit = pareto_mobo[torch.argsort(pareto_mobo[:, 0], descending=True)]
        if len(sorted_by_profit) > 1:
            high_profit_mobo = sorted_by_profit[1]
        sorted_by_waste = pareto_mobo[torch.argsort(pareto_mobo[:, 1])]
        if len(sorted_by_waste) > 1:
            low_waste_mobo = sorted_by_waste[1]
else:
    print("警告：帕累托前沿解不足2个")
    high_profit_mobo = pareto_mobo[0]
    low_waste_mobo = pareto_mobo[0]

# 找到对应的决策变量
mobo_x_history = last_run_mobo_x
mobo_y_history = last_run_mobo_y

dist_to_high_profit = torch.norm(mobo_y_history - high_profit_mobo, dim=1)
high_profit_x_mobo = mobo_x_history[torch.argmin(dist_to_high_profit)]

dist_to_low_waste = torch.norm(mobo_y_history - low_waste_mobo, dim=1)
low_waste_x_mobo = mobo_x_history[torch.argmin(dist_to_low_waste)]

# NSGA-II
last_gen = last_res.history[-1]
nsga_x_final = last_gen.pop.get("X")
nsga_y_final = -last_gen.pop.get("F")

nsga_x_final_tensor = torch.tensor(nsga_x_final, **tkwargs)
nsga_y_final_tensor = torch.tensor(nsga_y_final, **tkwargs)

pareto_nsga = nsga_y_final_tensor[is_non_dominated(nsga_y_final_tensor)]
pareto_nsga = pareto_nsga[torch.argsort(pareto_nsga[:, 0])]

print(f"NSGA-II帕累托前沿包含 {len(pareto_nsga)} 个非支配解")

if len(pareto_nsga) >= 2:
    high_profit_nsga = pareto_nsga[torch.argmax(pareto_nsga[:, 0])]
    low_waste_nsga = pareto_nsga[torch.argmin(pareto_nsga[:, 1])]
    
    if torch.allclose(high_profit_nsga, low_waste_nsga, rtol=1e-4, atol=1e-4):
        print("警告：NSGA-II高利润解与低废物解重合，尝试寻找次优解...")
        sorted_by_profit = pareto_nsga[torch.argsort(pareto_nsga[:, 0], descending=True)]
        if len(sorted_by_profit) > 1:
            high_profit_nsga = sorted_by_profit[1]
        sorted_by_waste = pareto_nsga[torch.argsort(pareto_nsga[:, 1])]
        if len(sorted_by_waste) > 1:
            low_waste_nsga = sorted_by_waste[1]
else:
    print("警告：NSGA-II帕累托前沿解不足2个")
    high_profit_nsga = pareto_nsga[0]
    low_waste_nsga = pareto_nsga[0]

dist_to_high_profit_nsga = torch.norm(nsga_y_final_tensor - high_profit_nsga, dim=1)
high_profit_x_nsga = nsga_x_final_tensor[torch.argmin(dist_to_high_profit_nsga)]

dist_to_low_waste_nsga = torch.norm(nsga_y_final_tensor - low_waste_nsga, dim=1)
low_waste_x_nsga = nsga_x_final_tensor[torch.argmin(dist_to_low_waste_nsga)]

# --- 7. 打印结果表格 ---
print("\n表5-5 qEHVI发现的典型帕累托前沿解")
print("-"*80)
print(f"{'解类型':<12} | {'F_B':<8} | {'T_R':<8} | {'利润':<10} | {'废物排放':<10}")
print("-"*80)
print(f"{'高利润解':<12} | {high_profit_x_mobo[0].item():<8.2f} | {high_profit_x_mobo[1].item():<8.2f} | "
      f"{high_profit_mobo[0].item():<10.1f} | {-high_profit_mobo[1].item():<10.1f}")
print(f"{'低废物解':<12} | {low_waste_x_mobo[0].item():<8.2f} | {low_waste_x_mobo[1].item():<8.2f} | "
      f"{low_waste_mobo[0].item():<10.1f} | {-low_waste_mobo[1].item():<10.1f}")

print("\n表5-6 NSGA-II发现的典型帕累托前沿解（对比用）")
print("-"*80)
print(f"{'解类型':<12} | {'F_B':<8} | {'T_R':<8} | {'利润':<10} | {'废物排放':<10}")
print("-"*80)
print(f"{'高利润解':<12} | {high_profit_x_nsga[0].item():<8.2f} | {high_profit_x_nsga[1].item():<8.2f} | "
      f"{high_profit_nsga[0].item():<10.1f} | {-high_profit_nsga[1].item():<10.1f}")
print(f"{'低废物解':<12} | {low_waste_x_nsga[0].item():<8.2f} | {low_waste_x_nsga[1].item():<8.2f} | "
      f"{low_waste_nsga[0].item():<10.1f} | {-low_waste_nsga[1].item():<10.1f}")

# --- 8. 工程权衡分析 ---
print("\n" + "="*80)
print("工程权衡分析（基于MOBO典型解）")
print("="*80)

if not torch.allclose(high_profit_mobo, low_waste_mobo, rtol=1e-4, atol=1e-4):
    profit_change = high_profit_mobo[0].item() - low_waste_mobo[0].item()
    waste_change = (-high_profit_mobo[1].item()) - (-low_waste_mobo[1].item())
    profit_rate = (profit_change / low_waste_mobo[0].item()) * 100
    waste_rate = (waste_change / (-low_waste_mobo[1].item())) * 100
    
    print(f"利润提升: {profit_change:.1f} ({profit_rate:.1f}%)")
    print(f"废物增加: {waste_change:.1f} ({waste_rate:.1f}%)")
    if waste_change != 0:
        print(f"权衡比率（利润/废物）: {profit_change/waste_change:.2f}")
    
    print("\n决策变量变化（低废物解 → 高利润解）:")
    var_names = ['F_B', 'T_R']
    for i, name in enumerate(var_names):
        change = high_profit_x_mobo[i].item() - low_waste_x_mobo[i].item()
        rate = (change / low_waste_x_mobo[i].item()) * 100
        print(f"  {name}: {low_waste_x_mobo[i].item():.2f} → {high_profit_x_mobo[i].item():.2f} "
              f"({change:+.2f}, {rate:+.1f}%)")
else:
    print("⚠️ 无法进行权衡分析：高利润解与低废物解重合")

# --- 9. 保存结果 ---
mobo_typical_df = pd.DataFrame({
    '解类型': ['高利润解', '低废物解'],
    'F_B': [high_profit_x_mobo[0].item(), low_waste_x_mobo[0].item()],
    'T_R': [high_profit_x_mobo[1].item(), low_waste_x_mobo[1].item()],
    '利润': [high_profit_mobo[0].item(), low_waste_mobo[0].item()],
    '废物排放': [-high_profit_mobo[1].item(), -low_waste_mobo[1].item()]
})
mobo_typical_df.to_csv('mobo_typical_solutions.csv', index=False, encoding='utf-8-sig')
print("\n已保存MOBO典型解到 mobo_typical_solutions.csv")

nsga_typical_df = pd.DataFrame({
    '解类型': ['高利润解', '低废物解'],
    'F_B': [high_profit_x_nsga[0].item(), low_waste_x_nsga[0].item()],
    'T_R': [high_profit_x_nsga[1].item(), low_waste_x_nsga[1].item()],
    '利润': [high_profit_nsga[0].item(), low_waste_nsga[0].item()],
    '废物排放': [-high_profit_nsga[1].item(), -low_waste_nsga[1].item()]
})
nsga_typical_df.to_csv('nsga_typical_solutions.csv', index=False, encoding='utf-8-sig')
print("已保存NSGA-II典型解到 nsga_typical_solutions.csv")

print("\n" + "="*80)
print("所有结果已保存完毕！")
print("="*80)