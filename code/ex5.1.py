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
from botorch.utils.multi_objective.pareto import is_non_dominated
from botorch.utils.multi_objective.box_decompositions.non_dominated import FastNondominatedPartitioning

import warnings
warnings.filterwarnings("ignore")

# --- 1. 科研风格配置 (还原你喜欢的风格) ---
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": '--',
    "legend.frameon": True,
    "legend.fancybox": True,
    "legend.shadow": True,
    "xtick.direction": "in",
    "ytick.direction": "in"
})

# 问题设置 (ZDT1, 6维)
n_var = 3
problem = get_problem("zdt1", n_var=n_var)
n_initial = 20
n_iterations = 20
batch_size = 4  # 略微增加 batch 以增加前沿密度
bounds = torch.stack([torch.zeros(n_var), torch.ones(n_var)])
ref_point = torch.tensor([-1.1, -1.1], dtype=torch.double)

def evaluate_zdt(X):
    return torch.tensor(problem.evaluate(X.numpy()), dtype=torch.double)

# --- 2. 数据生成与优化 ---
torch.manual_seed(1)
train_x = draw_sobol_samples(bounds=bounds, n=n_initial, q=1).squeeze(1).to(dtype=torch.double)
train_obj = evaluate_zdt(train_x)
initial_obj = train_obj.clone()

print("Optimizing with qEHVI...")
for i in range(n_iterations):
    model = SingleTaskGP(train_x, -train_obj, outcome_transform=Standardize(m=2))
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)
    with torch.no_grad():
        partitioning = FastNondominatedPartitioning(ref_point=ref_point, Y=model.posterior(train_x).mean)
    acq_func = qExpectedHypervolumeImprovement(model=model, ref_point=ref_point, partitioning=partitioning)
    candidates, _ = optimize_acqf(acq_func, bounds=bounds, q=batch_size, num_restarts=20, raw_samples=1024)
    new_obj = evaluate_zdt(candidates)
    train_x = torch.cat([train_x, candidates]); train_obj = torch.cat([train_obj, new_obj])

# --- 3. 双子图科研绘图逻辑 ---
def plot_research_dual_view(train_obj, initial_obj, problem):
    f1, f2 = train_obj[:, 0].numpy(), train_obj[:, 1].numpy()
    f1_init, f2_init = initial_obj[:, 0].numpy(), initial_obj[:, 1].numpy()
    pf = problem.pareto_front()
    pareto_mask = is_non_dominated(-train_obj).numpy()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7), dpi=100)
    
    for ax in [ax1, ax2]:
        # 1. 理论前沿 (底层)
        ax.plot(pf[:, 0], pf[:, 1], 'k-', lw=2, label='True Pareto Front', zorder=1)
        # 2. 所有的评估点 (浅灰色)
        ax.scatter(f1[n_initial:], f2[n_initial:], c='silver', s=25, alpha=0.5, label='Evaluated Samples', zorder=2)
        # 3. 初始化样本 (灰色叉号 - 显式 zorder=10 确保不被遮挡)
        ax.scatter(f1_init, f2_init, c='dimgray', marker='x', s=60, lw=1.5, label='Initial Samples', zorder=10)
        # 4. 最终观测到的前沿点 (带边框的蓝色圆点)
        ax.scatter(f1[pareto_mask], f2[pareto_mask], c='#0072B2', edgecolors='k', lw=0.5, s=75, label='Observed Pareto Front', zorder=5)
        
        ax.set_xlabel(r"Objective $f_1$")
        ax.set_ylabel(r"Objective $f_2$")

    # 左图：全景展示 (解决你看不到初始化样本的问题)
    ax1.set_title("(a) Global Search Process", pad=15)
    # 动态设定 Y 轴上限，确保包含所有初始化点
    ax1.set_ylim(-0.5, max(f2_init.max(), 1.5) + 0.5)
    ax1.legend(loc='upper right')

    # 右图：局部收敛展示 (展示 qEHVI 的可行性)
    ax2.set_title("(b) Pareto Front Convergence (Zoom-in)", pad=15)
    ax2.set_xlim(-0.05, 1.05)
    ax2.set_ylim(-0.05, 1.1)
    ax2.legend(loc='upper right')

    plt.tight_layout()
    plt.show()

plot_research_dual_view(train_obj, initial_obj, problem)