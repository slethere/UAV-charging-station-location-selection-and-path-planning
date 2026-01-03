#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试脚本：验证遗传算法是否产生不同的结果
"""
import subprocess
import sys
import time
import re

def run_algorithm_and_extract_result():
    """运行算法并提取结果"""
    try:
        # 运行主程序
        result = subprocess.run([sys.executable, 'yichuan.py'], 
                              capture_output=True, text=True, 
                              timeout=300, encoding='utf-8')
        
        if result.returncode != 0:
            print(f"程序运行出错: {result.stderr}")
            return None
            
        output = result.stdout
        
        # 提取关键信息
        info = {}
        
        # 提取随机种子
        seed_match = re.search(r'程序启动，使用全局随机种子: (\d+)', output)
        if seed_match:
            info['global_seed'] = seed_match.group(1)
            
        charging_seed_match = re.search(r'使用随机种子: (\d+)', output)
        if charging_seed_match:
            info['charging_seed'] = charging_seed_match.group(1)
            
        alns_seed_match = re.search(r'ALNS算法使用随机种子: (\d+)', output)
        if alns_seed_match:
            info['alns_seed'] = alns_seed_match.group(1)
        
        # 提取初始解距离
        initial_match = re.search(r'初始解总距离: ([\d.]+)km', output)
        if initial_match:
            info['initial_distance'] = float(initial_match.group(1))
            
        # 提取优化后距离
        optimized_match = re.search(r'ALNS优化后总距离: ([\d.]+)km', output)
        if optimized_match:
            info['optimized_distance'] = float(optimized_match.group(1))
            
        # 提取总飞行距离
        total_match = re.search(r'总飞行距离：([\d.]+)km', output)
        if total_match:
            info['total_distance'] = float(total_match.group(1))
            
        # 提取优化率
        optimization_match = re.search(r'优化率: ([\d.]+)%', output)
        if optimization_match:
            info['optimization_rate'] = float(optimization_match.group(1))
            
        return info
        
    except subprocess.TimeoutExpired:
        print("程序运行超时")
        return None
    except Exception as e:
        print(f"运行出错: {e}")
        return None

def main():
    print("开始测试遗传算法的随机性...")
    print("=" * 60)
    
    results = []
    num_runs = 3  # 运行3次测试
    
    for i in range(num_runs):
        print(f"\n第 {i+1} 次运行:")
        print("-" * 40)
        
        start_time = time.time()
        result = run_algorithm_and_extract_result()
        end_time = time.time()
        
        if result:
            results.append(result)
            print(f"运行时间: {end_time - start_time:.2f}秒")
            print(f"全局种子: {result.get('global_seed', 'N/A')}")
            print(f"充电站种子: {result.get('charging_seed', 'N/A')}")
            print(f"ALNS种子: {result.get('alns_seed', 'N/A')}")
            print(f"初始距离: {result.get('initial_distance', 'N/A'):.2f}km")
            print(f"优化距离: {result.get('optimized_distance', 'N/A'):.2f}km")
            print(f"总距离: {result.get('total_distance', 'N/A'):.2f}km")
            print(f"优化率: {result.get('optimization_rate', 'N/A'):.2f}%")
        else:
            print("运行失败")
            
        # 等待一秒确保时间戳不同
        if i < num_runs - 1:
            time.sleep(1)
    
    # 分析结果
    print("\n" + "=" * 60)
    print("结果分析:")
    print("=" * 60)
    
    if len(results) < 2:
        print("运行次数不足，无法比较")
        return
        
    # 检查种子是否不同
    global_seeds = [r.get('global_seed') for r in results if r.get('global_seed')]
    charging_seeds = [r.get('charging_seed') for r in results if r.get('charging_seed')]
    alns_seeds = [r.get('alns_seed') for r in results if r.get('alns_seed')]
    
    print(f"全局种子是否不同: {'是' if len(set(global_seeds)) == len(global_seeds) else '否'}")
    print(f"充电站种子是否不同: {'是' if len(set(charging_seeds)) == len(charging_seeds) else '否'}")
    print(f"ALNS种子是否不同: {'是' if len(set(alns_seeds)) == len(alns_seeds) else '否'}")
    
    # 检查结果是否不同
    initial_distances = [r.get('initial_distance') for r in results if r.get('initial_distance')]
    optimized_distances = [r.get('optimized_distance') for r in results if r.get('optimized_distance')]
    total_distances = [r.get('total_distance') for r in results if r.get('total_distance')]
    
    print(f"\n初始距离范围: {min(initial_distances):.2f} - {max(initial_distances):.2f}km")
    print(f"优化距离范围: {min(optimized_distances):.2f} - {max(optimized_distances):.2f}km")
    print(f"总距离范围: {min(total_distances):.2f} - {max(total_distances):.2f}km")
    
    # 检查结果的差异性
    initial_unique = len(set([round(d, 2) for d in initial_distances]))
    optimized_unique = len(set([round(d, 2) for d in optimized_distances]))
    total_unique = len(set([round(d, 2) for d in total_distances]))
    
    print(f"\n结果差异性分析:")
    print(f"初始距离不同值数量: {initial_unique}/{len(initial_distances)}")
    print(f"优化距离不同值数量: {optimized_unique}/{len(optimized_distances)}")
    print(f"总距离不同值数量: {total_unique}/{len(total_distances)}")
    
    if initial_unique > 1 or optimized_unique > 1 or total_unique > 1:
        print("\n✅ 成功！算法现在产生不同的结果")
    else:
        print("\n❌ 失败！算法仍然产生相同的结果")
        
    print("\n详细结果对比:")
    for i, result in enumerate(results):
        print(f"运行 {i+1}: 初始={result.get('initial_distance', 0):.2f}, "
              f"优化={result.get('optimized_distance', 0):.2f}, "
              f"总计={result.get('total_distance', 0):.2f}")

if __name__ == "__main__":
    main()




