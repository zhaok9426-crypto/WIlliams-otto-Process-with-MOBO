import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from tqdm import tqdm
import sys
import warnings

# --- BoTorch 核心组件 ---
from botorch.models import SingleTaskGP
from botorch.models.transforms import Standardize
from botorch.fit import fit_gpytorch_mll
from botorch.acquisition.multi_objective import (
    qExpectedHypervolumeImprovement, 
    qNoisyExpectedHypervolumeImprovement
)
from botorch.acquisition.objective import GenericMCObjective 
from botorch.acquisition.monte_carlo import qExpectedImprovement
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch.utils.sampling import draw_sobol_samples
from botorch.utils.multi_objective.box_decompositions.dominated import DominatedPartitioning
from botorch.utils.multi_objective.box_decompositions.non_dominated import FastNondominatedPartitioning
from botorch.utils.multi_objective.pareto import is_non_dominated
from botorch.utils.multi_objective.scalarization import get_chebyshev_scalarization

# --- PyMOO 指标与算法 ---
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.algorithms.moo.rvea import RVEA
from pymoo.optimize import minimize
from pymoo.problems import get_problem
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.indicators.hv import HV
from pymoo.indicators.igd import IGD
from pymoo.indicators.gd import GD

warnings.filterwarnings("ignore")

# --- 1. 实验参数配置 ---
N_RUNS = 3
TOTAL_EVALS = 200
N_VAR = 3
PROBLEM_NAME = "zdt4"
problem_pymoo = get_problem(PROBLEM_NAME, n_var=N_VAR)
pf_true = problem_pymoo.pareto_front()

ref_point_torch = torch.tensor([-1.1, -1.1], dtype=torch.double)
ref_point_pymoo = np.array([1.1, 1.1])
bounds = torch.stack([torch.zeros(N_VAR), torch.ones(N_VAR)])

# 完整的 7 种算法列表
algos = ["qEHVI", "qNEHVI", "qNParEGO", "NSGA2", "NSGA3", "MOEAD", "RVEA"]

plt.rcParams.update({
    "font.family": "serif", "font.size": 11, "axes.grid": True,
    "grid.alpha": 0.3, "grid.linestyle": '--', "legend.shadow": True,
    "xtick.direction": "in", "ytick.direction": "in"
})

# --- 2. 辅助指标计算函数 ---
def calculate_spacing(F):
    if len(F) <= 1: return 0.0
    d = np.zeros(len(F))
    for i in range(len(F)):
        d[i] = np.min(np.sum(np.abs(F[i] - F[np.arange(len(F)) != i]), axis=1))
    return np.sqrt(np.sum((np.mean(d) - d)**2) / (len(F) - 1))

def calculate_c_metric(A, B):
    if len(B) == 0: return 0.0
    count = sum(1 for b in B if np.any(np.all(A <= b, axis=1) & np.any(A < b, axis=1)))
    return count / len(B)

# --- 3. 算法执行引擎 ---

def run_bo_algos(algo_name, n_run):
    torch.manual_seed(n_run)
    # LHS 初始采样 (n=10)
    train_x = draw_sobol_samples(bounds=bounds, n=10, q=1).squeeze(1).double()
    train_obj = torch.tensor(problem_pymoo.evaluate(train_x.numpy()), dtype=torch.double)
    hv_history = [DominatedPartitioning(ref_point=ref_point_torch, Y=-train_obj).compute_hypervolume().item()]
    
    for _ in range(TOTAL_EVALS - 10):
        # 拟合 GP 模型 (BoTorch 内部按最大化处理，传入 -train_obj)
        model = SingleTaskGP(train_x, -train_obj, outcome_transform=Standardize(m=2))
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll)
        
        if algo_name == "qEHVI":
            with torch.no_grad():
                partitioning = FastNondominatedPartitioning(ref_point=ref_point_torch, Y=model.posterior(train_x).mean)
            acq_func = qExpectedHypervolumeImprovement(model=model, ref_point=ref_point_torch, partitioning=partitioning)
        elif algo_name == "qNEHVI":
            acq_func = qNoisyExpectedHypervolumeImprovement(model=model, ref_point=ref_point_torch, X_baseline=train_x)
        elif algo_name == "qNParEGO":
            weights = torch.rand(2).double(); weights /= weights.sum()
            # 修正后的 GenericMCObjective 调用方式：直接传入 lambda
            chebyshev_func = get_chebyshev_scalarization(weights=weights, Y=-train_obj)
            scalar_obj = GenericMCObjective(objective=chebyshev_func)
            
            acq_func = qExpectedImprovement(
                model=model, 
                best_f=scalar_obj(-train_obj).max(), 
                objective=scalar_obj
            )

        candidate, _ = optimize_acqf(acq_func, bounds=bounds, q=1, num_restarts=10, raw_samples=512)
        new_obj = torch.tensor(problem_pymoo.evaluate(candidate.numpy()), dtype=torch.double)
        train_x = torch.cat([train_x, candidate]); train_obj = torch.cat([train_obj, new_obj])
        
        # 记录 HV
        hv_history.append(DominatedPartitioning(ref_point=ref_point_torch, Y=-train_obj).compute_hypervolume().item())
        
    return train_obj.numpy(), hv_history

def run_ea_algos(algo_name, n_run):
    pop_size, n_gen = 50, 4
    if algo_name == "NSGA2": algo = NSGA2(pop_size=pop_size)
    elif algo_name == "NSGA3":
        algo = NSGA3(pop_size=pop_size, ref_dirs=get_reference_directions("das-dennis", 2, n_partitions=pop_size-1))
    elif algo_name == "MOEAD":
        algo = MOEAD(ref_dirs=get_reference_directions("das-dennis", 2, n_partitions=pop_size-1), n_neighbors=15)
    elif algo_name == "RVEA":
        algo = RVEA(ref_dirs=get_reference_directions("das-dennis", 2, n_partitions=pop_size-1))
    
    res = minimize(problem_pymoo, algo, ('n_gen', n_gen), seed=n_run, verbose=False, save_history=True)
    hv_ind = HV(ref_point=ref_point_pymoo)
    # 扩展代更新历史，以对齐总评估次数
    hv_history = np.repeat([hv_ind.do(h.opt.get("F")) for h in res.history], pop_size).tolist()
    return res.F, hv_history

# --- 4. 实验主循环 ---
results_data = {name: {"hv_curve": [], "final_pf_list": []} for name in algos}

print(f"{'='*60}\nBenchmark: {PROBLEM_NAME} (7 Algos) | 200 Evals | {N_RUNS} Runs\n{'='*60}")
for name in algos:
    pbar = tqdm(range(N_RUNS), desc=f"Algo: {name:9}", file=sys.stdout)
    for r in pbar:
        if name.startswith("q"):
            pf, hvs = run_bo_algos(name, r)
        else:
            pf, hvs = run_ea_algos(name, r)
        results_data[name]["hv_curve"].append(hvs)
        results_data[name]["final_pf_list"].append(pf)
        pbar.set_postfix({"HV": f"{hvs[-1]:.4f}"})

# --- 5. 指标统计与输出 ---
hv_obj, igd_obj, gd_obj = HV(ref_point=ref_point_pymoo), IGD(pf_true), GD(pf_true)
report = []

for name in algos:
    m_hv, m_igd, m_gd, m_spacing = [], [], [], []
    for pf in results_data[name]["final_pf_list"]:
        # 仅对非支配解进行指标评估
        mask = is_non_dominated(-torch.tensor(pf)).numpy()
        cur_pf = pf[mask]
        m_hv.append(hv_obj.do(cur_pf))
        m_igd.append(igd_obj.do(cur_pf))
        m_gd.append(gd_obj.do(cur_pf))
        m_spacing.append(calculate_spacing(cur_pf))
    
    report.append({
        "Algorithm": name,
        "HV(↑)": f"{np.mean(m_hv):.4f}±{np.std(m_hv):.4f}",
        "IGD(↓)": f"{np.mean(m_igd):.4f}±{np.std(m_igd):.4f}",
        "GD(↓)": f"{np.mean(m_gd):.4f}±{np.std(m_gd):.4f}",
        "Spacing(↓)": f"{np.mean(m_spacing):.4f}±{np.std(m_spacing):.4f}"
    })

print("\nTable 5.1: Performance Metrics (7 Algorithms)")
print(pd.DataFrame(report).to_string(index=False))

# --- 6. 绘图：HV 收敛曲线 ---
plt.figure(figsize=(10, 6))
for name in algos:
    curve = np.array(results_data[name]["hv_curve"])
    mean = curve.mean(axis=0)
    plt.plot(mean, label=name, lw=2)
plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
plt.title(f"Hypervolume Convergence Comparison (30 Runs)", pad=15)
plt.xlabel("Total Evaluations")
plt.ylabel("Hypervolume (HV)")
plt.legend(loc='lower right')
plt.tight_layout()
plt.show()