#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import sys
import os

# 导入incremental_alignment_embedding中的类
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from incremental_alignment_embedding import IncrementalAlignmentAnalyzer

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ===================== 1. 从真实数据加载偏差路径 =====================

def load_real_bias_paths(input_file: str = 'math_cot_results.json', 
                         max_samples: int = None,
                         use_cache: bool = True):
    print("="*80)
    print("从真实数据加载偏差路径")
    print("="*80)
    print()
    
    cache_file = 'real_bias_paths_cache.json'
    
    # 尝试从缓存加载
    if use_cache and os.path.exists(cache_file):
        print(f"从缓存加载: {cache_file}...")
        try:
            with open(cache_file, 'r', encoding='utf-8') as f:
                cached_data = json.load(f)
            print(f"成功加载 {len(cached_data)} 个样本的缓存数据")
            if max_samples:
                cached_data = cached_data[:max_samples]
            return cached_data
        except Exception as e:
            print(f"缓存加载失败: {e}，重新计算...")
    
    # 读取原始数据
    print(f"正在读取文件: {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if max_samples:
        data = data[:max_samples]
    
    print(f"开始分析 {len(data)} 个样本...")
    print("（这可能需要一些时间，因为需要计算embedding）\n")
    
    real_paths = []
    
    for i, item in enumerate(tqdm(data, desc="计算偏差路径")):
        problem_id = item.get('problem_id', i + 1)
        model_response = item.get('model_response', '')
        cot_native = item.get('CoT_Native_Reasoning', '')
        
        if not model_response or not cot_native:
            continue
        
        if model_response.startswith('ERROR:'):
            continue
        
        try:
            # 创建分析器
            analyzer = IncrementalAlignmentAnalyzer(
                reference_text=model_response,
                target_text=cot_native,
                embedding_method='mean'
            )
            
            # 预计算embedding
            analyzer.precompute_embeddings()
            
            # 执行对齐
            analyzer.align_sentences()
            
            # 计算累积差异度
            analyzer.compute_incremental_differences()
            
            differences = analyzer.cumulative_differences
            if differences and len(differences) > 0:
                real_paths.append({
                    'problem_id': problem_id,
                    'differences': differences,
                    'final_difference': differences[-1],
                    'total_sentences': len(differences)
                })
        except Exception as e:
            print(f"\n问题 {problem_id} 处理失败: {e}")
            continue
    
    # 保存缓存
    if use_cache:
        print(f"\n保存缓存到: {cache_file}...")
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(real_paths, f, ensure_ascii=False, indent=2)
    
    print(f"\n成功加载 {len(real_paths)} 个有效样本")
    return real_paths


# ===================== 2. 使用真实路径的模拟器 =====================

def _x0_from_path(path: np.ndarray, initial_frac: Optional[float]) -> float:
    if len(path) == 0:
        return 0.0
    if initial_frac is None:
        return float(path[0])
    n_points = max(1, int(len(path) * float(initial_frac)))
    return float(np.mean(path[:n_points]))


def simulate_path_with_real_data(
    real_paths: list,
    delta_threshold: float = 0.3,
    Delta_t: float = 1e-3,
    only_exited: bool = True,
    initial_frac: Optional[float] = None,
):
    simulated_paths = []
    exited_count = 0
    total_count = 0
    
    for path_data in tqdm(real_paths, desc="处理真实路径"):
        differences = np.array(path_data['differences'])
        total_count += 1
        
        # 直接使用偏差值作为状态x，不需要归一化
        # x = differences[i]
        path = differences.copy()
        
        # 找到退出时间（首次达到或超过阈值的时间）
        tau_D = None
        exited = False  # 标记是否达到偏差阈值
        
        for i, x in enumerate(path):
            if x >= delta_threshold:
                tau_D = i * Delta_t
                exited = True  # 达到偏差阈值，退出
                break
        
        # 如果未退出，使用最大时间
        if tau_D is None:
            tau_D = len(path) * Delta_t
            exited = False  # 未达到阈值
        
        # 如果只保留退出的样本，且当前样本未退出，则跳过
        if only_exited and not exited:
            continue
        
        # boundary_val用于后续计算：1.0表示达到阈值（对应g1），0.0表示未达到（对应g0）
        boundary_val = 1.0 if exited else 0.0
        
        exited_count += 1
        
        # 构建时间序列
        time_steps = np.arange(0, len(path)) * Delta_t
        
        simulated_paths.append({
            "x0": _x0_from_path(path, initial_frac),
            'tau_D': tau_D,
            'time_steps': time_steps,
            'path': path,  # 路径就是偏差序列
            'boundary_val': boundary_val,
            'problem_id': path_data['problem_id']
        })
    
    print(f"\n路径统计: 总数={total_count}, 退出={exited_count}, 保留={len(simulated_paths)}")
    return simulated_paths


def estimate_pi_x_from_real_paths(simulated_paths: list, 
                                  x0: float,
                                  func,
                                  x_tolerance: float = 0.05):
    samples = []
    
    for path_data in simulated_paths:
        # 匹配相近的初始状态
        if abs(path_data['x0'] - x0) <= x_tolerance:
            tau_D = path_data['tau_D']
            time_steps = path_data['time_steps']
            path = path_data['path']
            boundary_val = path_data['boundary_val']
            
            samples.append(func(tau_D, time_steps, path, boundary_val))
    
    if len(samples) == 0:
        return 0.0, 0.0
    
    return np.mean(samples), np.std(samples)


def solve_u_x_with_real_data(real_paths: list,
                             x_list: np.ndarray,
                             delta_threshold: float = 0.3,
                             Delta_t: float = 1e-3,
                             g0: float = 0.0,
                             g1: float = 1.0,
                             tol: float = 1e-4,
                             max_iter: int = 10,
                             only_exited: bool = True,
                             initial_u: np.ndarray = None,
                             x_tolerance: float = 0.05,
                             initial_frac: Optional[float] = None):
    print("\n" + "="*80)
    print("使用真实数据求解超限势函数 u(x)")
    print("="*80)
    print()
    
    # 将真实路径转换为模拟路径
    print("正在转换真实路径...")
    if only_exited:
        print("只保留退出的样本（偏差达到阈值）")
    simulated_paths = simulate_path_with_real_data(
        real_paths,
        delta_threshold,
        Delta_t,
        only_exited=only_exited,
        initial_frac=initial_frac,
    )
    print(f"成功转换 {len(simulated_paths)} 条路径")
    
    # 初始化u(x)
    print("\n初始化 u(x)...")
    if initial_u is not None:
        # 使用提供的初始值（通常是实际统计的超过阈值比例）
        if len(initial_u) != len(x_list):
            raise ValueError(f"initial_u长度({len(initial_u)})与x_list长度({len(x_list)})不匹配")
        u = initial_u.copy()
        print(f"使用提供的初始值初始化u(x)，范围: [{np.min(u):.4f}, {np.max(u):.4f}]")
        # 确保x=0时不为0（如果为0，使用第一个非零值或一个小的正数）
        if len(u) > 0 and u[0] == 0.0:
            # 找到第一个非零值
            first_nonzero_idx = np.where(u > 0)[0]
            if len(first_nonzero_idx) > 0:
                u[0] = u[first_nonzero_idx[0]] * 0.5  # 使用第一个非零值的一半
                print(f"调整u(0)从0到{u[0]:.4f}")
            else:
                u[0] = 0.01  # 如果全部为0，使用一个小的正数
                print(f"调整u(0)从0到{u[0]:.4f}")
    else:
        # 使用RHS初始化
        u = np.zeros_like(x_list)
        for i, x0 in enumerate(tqdm(x_list, desc="初始化")):
            # 计算RHS(x) = Πₓ(1_{tau_D<∞} g(ξ_tau_D))
            def rhs_func(tau, t, p, b):
                # boundary_val: 1.0表示达到偏差阈值（退出），0.0表示未达到（未退出）
                # 如果达到偏差阈值（b=1.0），返回g1；否则返回0（未退出时g(ξ_tau_D)=0）
                if b >= 0.99:  # b=1.0 表示达到偏差阈值
                    return g1
                return 0.0
            
            u[i], _ = estimate_pi_x_from_real_paths(simulated_paths, x0, rhs_func, x_tolerance=x_tolerance)
        
        # 确保x=0时不为0
        if len(u) > 0 and u[0] == 0.0:
            first_nonzero_idx = np.where(u > 0)[0]
            if len(first_nonzero_idx) > 0:
                u[0] = u[first_nonzero_idx[0]] * 0.5
            else:
                u[0] = 0.01
    
    # 迭代更新u(x)
    print("\n开始迭代求解...")
    for iter in range(max_iter):
        u_prev = u.copy()
        
        for i, x0 in enumerate(tqdm(x_list, desc=f"迭代 {iter+1}/{max_iter}")):
            # 计算RHS(x)
            def rhs_func(tau, t, p, b):
                # boundary_val: 1.0表示达到偏差阈值（退出），0.0表示未达到（未退出）
                # 如果达到偏差阈值（b=1.0），返回g1；否则返回0（未退出时g(ξ_tau_D)=0）
                if b >= 0.99:  # b=1.0 表示达到偏差阈值
                    return g1
                return 0.0
            
            rhs, _ = estimate_pi_x_from_real_paths(simulated_paths, x0, rhs_func, x_tolerance=x_tolerance)
            
            # 计算非线性项NL(x) = Πₓ(∫₀^tau_D u(ξ_s)² ds)
            def nl_func(tau_D, time_steps, path, boundary_val):
                # 找到退出时间对应的索引
                tau_idx = min(int(tau_D / Delta_t), len(path) - 1)
                # 插值得到u(ξ_s)，path中的值就是偏差值（状态x）
                u_path = np.interp(path[:tau_idx+1], x_list, u_prev)
                # 数值积分
                integral = Delta_t * np.sum(u_path**2)
                return integral
            
            nl, _ = estimate_pi_x_from_real_paths(simulated_paths, x0, nl_func, x_tolerance=x_tolerance)
            
            # 更新u(x)
            u[i] = rhs - 2 * nl
        
        # 检查收敛性
        max_err = np.max(np.abs(u - u_prev))
        print(f"迭代 {iter+1}，最大误差：{max_err:.6f}")
        if max_err < tol:
            print(f"u(x)收敛，迭代次数：{iter+1}")
            break
    
    return u


# ===================== 3. 主函数 =====================

def main():
    # 参数设置
    input_file = 
    max_samples = None  # 限制样本数以加快速度（None表示全部，但计算embedding会很慢）
    # x_list是初始偏差值的范围，在我们的场景中x就是differences[i]
    # 根据真实数据，偏差通常在[0, 0.3]之间，我们设置[0, 0.5]以覆盖所有可能
    delta_threshold = 0.3  # 偏差阈值（当偏差达到此值时认为"退出"）
    # 生成x_list：从0到delta_threshold，使用固定数量的点
    num_points = 50  # 可以根据需要调整
    x_list = np.linspace(0.0, delta_threshold, num_points)  # 待求解的初始状态（初始偏差值）
    Delta_t = 1e-3
    g0 = 0.0
    g1 = 1.0
    
    # 步骤1：加载真实偏差路径
    real_paths = load_real_bias_paths(input_file, max_samples=max_samples)
    
    if len(real_paths) == 0:
        print("错误: 没有加载到有效的偏差路径")
        return
    
    # 步骤2：先计算实际统计的超过阈值比例，用于初始化u(x)
    # 加载所有路径（包括未退出的），需要保留原始偏差路径信息
    all_simulated_paths = simulate_path_with_real_data(
        real_paths, delta_threshold, Delta_t, only_exited=False
    )
    
    # 计算每个初始偏差x下的比例
    exceed_ratios = []
    x_tolerance = 0.05  # 匹配初始偏差的容差
    
    for x0 in tqdm(x_list, desc="计算超过阈值比例"):
        # 筛选出初始偏差接近x0的样本
        samples_with_initial_x = []
        
        for path_data in all_simulated_paths:
            #initial_bias = path_data['x0']  # 初始偏差值
            # 计算序列前10%的偏差的均值作为初始偏差
            path = path_data['path']
            if len(path) > 0:
                # 取前10%的数据点
                n_points = max(1, int(len(path) * 0.1))
                initial_bias = np.mean(path[:n_points])
            else:
                initial_bias = path_data['x0']  # 如果路径为空，使用原始x0
            
            # 检查初始偏差是否接近x0
            if abs(initial_bias - x0) <= x_tolerance:
                samples_with_initial_x.append(path_data)
        
        if len(samples_with_initial_x) == 0:
            exceed_ratios.append(0.0)
            print(f"  x={x0:.3f}: 没有初始偏差接近此值的样本")
            continue
        
        # 在这些初始偏差为x的样本中，计算最终突破阈值的比例
        exceeded_count = sum(1 for s in samples_with_initial_x 
                            if s['boundary_val'] >= 0.99)  # boundary_val=1.0表示突破阈值
        ratio = exceeded_count / len(samples_with_initial_x) if len(samples_with_initial_x) > 0 else 0.0
        exceed_ratios.append(ratio)
        
        print(f"  x={x0:.3f}: 初始偏差接近x的样本数={len(samples_with_initial_x)}, 突破阈值={exceeded_count}, 比例={ratio:.4f}")
    
    exceed_ratios = np.array(exceed_ratios)
    
    # 检查长度是否匹配
    if len(exceed_ratios) != len(x_list):
        # 如果长度不匹配，可能需要调整
        if len(exceed_ratios) < len(x_list):
            # 在末尾补0
            exceed_ratios = np.pad(exceed_ratios, (0, len(x_list) - len(exceed_ratios)), 'constant', constant_values=0.0)
        else:
            # 截断
            exceed_ratios = exceed_ratios[:len(x_list)]
    
    # 步骤2.5：使用实际统计比例初始化u(x)，然后迭代求解
    try:
        u_real = solve_u_x_with_real_data(
            real_paths, x_list, delta_threshold, Delta_t, g0, g1, 
            only_exited=False, initial_u=exceed_ratios
        )
    except Exception as e:
        print(f"错误: 求解u(x)时出错: {e}")
        import traceback
        traceback.print_exc()
        return
    
    for x, u_val in zip(x_list, u_real):
        print(f"  x={x:.2f}: u(x)={u_val:.6f}")
    
    # 可视化真实数据结果
    plt.figure(figsize=(12, 6))
    plt.plot(x_list, u_real, 'o-', label="u(x)（理论求解）", 
             color="red", linewidth=2, markersize=6)
    plt.plot(x_list, exceed_ratios, 's-', label="超过阈值比例（实际统计）", 
             color="blue", linewidth=2, markersize=6)
    plt.xlabel("初始状态 x（初始偏差值）", fontsize=12)
    plt.ylabel("偏差超限风险 / 超过阈值比例", fontsize=12)
    plt.title("基于真实思维链数据的偏差超限风险：理论求解 vs 实际统计", fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig('real_data_u_x_initial_bias.png', dpi=300, bbox_inches='tight')
    print(f"\n结果图已保存到: real_data_u_x_initial_bias.png")
    plt.close()


if __name__ == "__main__":
    main()

