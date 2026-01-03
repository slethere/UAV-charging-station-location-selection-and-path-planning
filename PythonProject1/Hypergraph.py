import math
import numpy as np
import csv
import gmplot
import webbrowser
import time
import random
from datetime import datetime
from typing import List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import networkx as nx
import community  # python-louvain库
from collections import defaultdict


class ChargingStation:
    def __init__(self, station_id, coordinates):
        self.id = station_id
        self.coordinates = coordinates  # (latitude, longitude)

class UAV:
    def __init__(self, uid, speed=40, load_speed_penalty=0.5, load_energy_penalty=0.3):
        self.id = uid
        self.base_speed = speed  # 基础速度（km/h）
        self.load_speed_penalty = load_speed_penalty  # 每单位负载减少的速度
        self.load_energy_penalty = load_energy_penalty  # 每单位负载增加的电量消耗/km
        self.max_battery = 25  # 最大电量（km）
        self.current_battery = 25
        self.route = []  # 存储任务ID序列
        self.total_distance = 0.0
        self.last_end_time = 0.0  # 初始化为时间戳0
        self.charge_log = []  # 充电记录
        self.charge_paths = []  # 充电路径坐标
        self.current_load = 0  # 当前负载


class Task:
    def __init__(self, task_id, sender_X, sender_Y, receiver_X, receiver_Y, otime, dronetime, order_cnt):
        self.task_id = int(task_id)
        self.sender = (float(sender_X), float(sender_Y))
        self.receiver = (float(receiver_X), float(receiver_Y))
        self.otime = datetime.strptime(otime.strip(), "%Y/%m/%d %H:%M")
        self.dronetime = datetime.strptime(dronetime.strip(), "%Y/%m/%d %H:%M")
        self.dronetime_ts = self.dronetime.timestamp()
        self.order_cnt = int(order_cnt)  # 负载属性


def read_tasks_from_csv(file_path):
    tasks = []
    with open(file_path, mode='r', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        for row in reader:
            tasks.append(Task(
                task_id=row['task_id'],
                sender_X=row['sender_X'],
                sender_Y=row['sender_Y'],
                receiver_X=row['receiver_X'],
                receiver_Y=row['receiver_Y'],
                otime=row['otime'],
                dronetime=row['dronetime'],
                order_cnt=row['order_cnt']
            ))
    return tasks


def generate_charging_stations(tasks: List[Task], n_clusters=10) -> List[ChargingStation]:
    """优化版充电站生成算法：融合任务热力分布与网络中心性"""
    # ===== 数据预处理 =====
    all_points = [p for task in tasks for p in [task.sender, task.receiver]]
    point_weights = defaultdict(int)  # 任务点热度统计
    for task in tasks:
        point_weights[task.sender] += 2  # 发货点权重更高
        point_weights[task.receiver] += 1

    # ===== 构建加权网络 =====
    G = nx.Graph()
    unique_points = list({(p[0], p[1]) for p in all_points})
    points_array = np.array([[p[0], p[1]] for p in unique_points])

    # 基于热力值的边权重计算
    for i in range(len(unique_points)):
        p1 = tuple(unique_points[i])
        for j in range(i + 1, len(unique_points)):
            p2 = tuple(unique_points[j])
            dist = distance(p1, p2)
            # 权重公式：热力乘积 / (距离 + 1) 避免除零
            weight = (point_weights[p1] * point_weights[p2]) / (dist + 1)
            G.add_edge(i, j, weight=weight)

    # ===== 改进的Louvain社区检测 =====
    partition = community.best_partition(G, resolution=2.5)  # 更高分辨率
    communities = defaultdict(list)
    for node, comm_id in partition.items():
        communities[comm_id].append(node)

    # ===== 动态社区筛选 =====
    # 过滤标准：社区内总热力值 > 平均值
    heat_values = [
        sum(point_weights[unique_points[node]] for node in nodes)
        for nodes in communities.values()
    ]
    avg_heat = np.mean(heat_values)
    valid_communities = [
                            nodes for nodes in communities.values()
                            if sum(point_weights[unique_points[node]] for node in nodes) > avg_heat
                        ][:n_clusters]

    # ===== 充电站选址策略 =====
    stations = []
    for comm_id, nodes in enumerate(valid_communities):
        # 计算社区内加权中心
        cluster_points = [unique_points[i] for i in nodes]
        weights = [point_weights[p] for p in cluster_points]

        # 加权中心计算
        weighted_center = np.average(
            np.array([[p[0], p[1]] for p in cluster_points]),
            axis=0,
            weights=weights
        )

        # 选择最近的实际任务点
        closest_point = min(
            cluster_points,
            key=lambda p: distance(p, weighted_center)
        )
        stations.append(ChargingStation(comm_id + 1, closest_point))

    # ===== 热力补充策略 =====
    # 补充剩余充电站（选择最高热力点）
    if len(stations) < n_clusters:
        top_points = sorted(
            point_weights.items(),
            key=lambda x: -x[1]
        )[:n_clusters - len(stations)]
        for idx, (point, _) in enumerate(top_points):
            stations.append(ChargingStation(
                len(stations) + 1,
                (point[0], point[1])
            ))

    # ===== 充电站去重 =====
    seen = set()
    unique_stations = []
    for s in stations:
        pos = (round(s.coordinates[0], 6), round(s.coordinates[1], 6))
        if pos not in seen:
            seen.add(pos)
            unique_stations.append(s)

    return unique_stations[:n_clusters]  # 确保数量准确
def calculate_warehouse(tasks: list) -> tuple:
    """仓库计算保持不变"""
    all_points = [p for task in tasks for p in [task.sender, task.receiver]]
    return (
        np.mean([p[0] for p in all_points]),
        np.mean([p[1] for p in all_points])
    )

def distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def find_nearest_station(position: Tuple[float, float], stations: List[ChargingStation]) -> ChargingStation:
    return min(stations, key=lambda s: distance(position, s.coordinates))

def calculate_single_uav_distance(uav_tasks: List[Task], charging_stations: List[ChargingStation],
                                  warehouse: Tuple[float, float], uav: UAV) -> float:
    total_dist = 0.0
    current_pos = warehouse
    uav.current_battery = uav.max_battery
    uav.current_load = 0
    current_time = uav_tasks[0].otime.timestamp() if uav_tasks else 0
    uav.charge_log.clear()
    uav.charge_paths.clear()

    for task in uav_tasks:
        # ========== 前置能量校验 ==========
        while True:  # 新增循环充电检查
            # 计算全程所需能量（到起点 + 执行任务 + 返回仓库）
            to_sender_dist = distance(current_pos, task.sender)
            task_dist = distance(task.sender, task.receiver)
            return_dist = distance(task.receiver, warehouse)

            energy_needed = (
                    to_sender_dist * 1.0 +  # 到起点
                    task_dist * (1 + task.order_cnt * uav.load_energy_penalty) +  # 执行任务
                    return_dist * 1.0  # 返回仓库
            )

            # 如果剩余电量足够完成完整流程则退出循环
            if uav.current_battery >= energy_needed:
                break

            # ========== 紧急充电逻辑 ==========
            nearest_station = find_nearest_station(current_pos, charging_stations)
            to_charge_dist = distance(current_pos, nearest_station.coordinates)

            # 检查能否到达充电站
            if uav.current_battery < to_charge_dist * 1.0:
                # 寻找最近的可用充电点（包括其他充电站）
                available_stations = [s for s in charging_stations if s.coordinates != current_pos]
                if not available_stations:
                    return float('inf')
                nearest_station = find_nearest_station(current_pos, available_stations)
                to_charge_dist = distance(current_pos, nearest_station.coordinates)
                if uav.current_battery < to_charge_dist * 1.0:
                    return float('inf')  # 彻底无法到达

            # 执行充电操作
            total_dist += to_charge_dist
            uav.current_battery -= to_charge_dist * 1.0
            charge_amount = uav.max_battery - uav.current_battery
            charge_time = charge_amount * 600  # 充电时间（秒）

            uav.charge_log.append((
                datetime.fromtimestamp(current_time).strftime("%Y/%m/%d %H:%M:%S"),
                f"紧急充电 {charge_amount:.1f}km 在充电站{nearest_station.id}"
            ))

            uav.current_battery = uav.max_battery
            current_time += (to_charge_dist / uav.base_speed) * 3600 + charge_time
            current_pos = nearest_station.coordinates
            uav.charge_paths.append({
                'from': current_pos,
                'to_charge': nearest_station,
                'to_task': task.sender
            })

        # ========== 正式执行任务流程 ==========
        # 飞往任务起点（无负载）
        to_sender_dist = distance(current_pos, task.sender)
        energy_used_to_sender = to_sender_dist * 1.0
        time_to_sender = (to_sender_dist / uav.base_speed) * 3600

        # 更新状态
        total_dist += to_sender_dist
        uav.current_battery -= energy_used_to_sender
        current_time += time_to_sender
        current_pos = task.sender

        # 执行任务（带负载）
        uav.current_load = task.order_cnt
        task_dist = distance(task.sender, task.receiver)
        adjusted_speed = max(uav.base_speed - uav.current_load * uav.load_speed_penalty, 1.0)
        energy_used_task = task_dist * (1 + uav.current_load * uav.load_energy_penalty)
        time_task = (task_dist / adjusted_speed) * 3600

        # 更新状态
        total_dist += task_dist
        uav.current_battery -= energy_used_task
        current_time += time_task
        current_pos = task.receiver
        uav.current_load = 0
        uav.last_end_time = current_time

    # 最后返回仓库（无负载）
    return_dist = distance(current_pos, warehouse)
    if uav.current_battery < return_dist * 1.0:
        return float('inf')
    total_dist += return_dist
    uav.total_distance = total_dist
    return total_dist

def total_distance(solution: List[List[Task]], charging_stations: List[ChargingStation],
                   warehouse: Tuple[float, float], uavs: List[UAV]) -> float:
    for uav in uavs:
        uav.current_battery = uav.max_battery
        uav.last_end_time = 0.0
        uav.charge_log.clear()
        uav.charge_paths.clear()

    return sum(calculate_single_uav_distance(uav_tasks, charging_stations, warehouse, uavs[i])
               for i, uav_tasks in enumerate(solution))


def generate_initial_solution(tasks: List[Task], K: int) -> List[List[Task]]:
    sorted_tasks = sorted(tasks, key=lambda t: t.dronetime_ts)
    return [sorted_tasks[i::K] for i in range(K)]


def swap_neighborhood(solution: List[List[Task]]) -> List[List[Task]]:
    new_solution = [uav_tasks.copy() for uav_tasks in solution]
    if len(new_solution) < 2:
        return new_solution

    uav1, uav2 = random.sample(range(len(new_solution)), 2)
    if len(new_solution[uav1]) == 0 or len(new_solution[uav2]) == 0:
        return new_solution

    i = random.randint(0, len(new_solution[uav1]) - 1)
    j = random.randint(0, len(new_solution[uav2]) - 1)
    new_solution[uav1][i], new_solution[uav2][j] = new_solution[uav2][j], new_solution[uav1][i]
    return new_solution


def insert_neighborhood(solution: List[List[Task]]) -> List[List[Task]]:
    new_solution = [uav_tasks.copy() for uav_tasks in solution]
    non_empty_uavs = [i for i, tasks in enumerate(new_solution) if len(tasks) > 0]
    if not non_empty_uavs:
        return new_solution

    src_uav = random.choice(non_empty_uavs)
    src_idx = random.randint(0, len(new_solution[src_uav]) - 1)
    task = new_solution[src_uav].pop(src_idx)
    dest_uav = random.randint(0, len(new_solution) - 1)
    dest_pos = random.randint(0, len(new_solution[dest_uav]))
    new_solution[dest_uav].insert(dest_pos, task)
    return new_solution


def is_solution_feasible(solution: List[List[Task]],
                         charging_stations: List[ChargingStation],
                         warehouse: Tuple[float, float],
                         uavs: List[UAV]) -> bool:
    """
    增强版解决方案可行性验证
    新增功能：
    1. 充电站覆盖半径检查
    2. 路径连续性校验
    3. 动态电量安全阈值
    4. 时间窗口重叠检测
    """
    # ========== 充电站覆盖校验 ==========
    coverage_radius = 8 # 充电站有效覆盖半径(km)
    all_task_points = set()
    for uav_tasks in solution:
        for task in uav_tasks:
            all_task_points.add(task.sender)
            all_task_points.add(task.receiver)

    # 验证所有任务点在充电站覆盖范围内
    for point in all_task_points:
        if all(distance(point, s.coordinates) > coverage_radius
               for s in charging_stations):
            print(f"警告：任务点 {point} 超出所有充电站覆盖范围")
            return False

    # ========== 无人机个体校验 ==========
    for uav_idx, uav_tasks in enumerate(solution):
        uav = uavs[uav_idx]
        uav.current_battery = uav.max_battery
        current_pos = warehouse
        current_time = 0
        last_receiver = warehouse

        # ========== 路径连续性校验 ==========
        for task in uav_tasks:
            # 校验路径连续性（当前终点必须等于下个起点或仓库）
            if not np.isclose(distance(last_receiver, task.sender), 0):
                detour_ratio = distance(last_receiver, task.sender) / \
                               distance(warehouse, task.sender)
                if detour_ratio > 1.9:  # 禁止超过80%的绕行
                    print(f"无人机{uav_idx} 路径不连续：{last_receiver} → {task.sender}")
                    return False

            # ========== 动态电量管理 ==========
            # 计算三段式能耗：当前位置→起点→终点→仓库
            energy_needed = (
                    distance(current_pos, task.sender) * 1.0 +
                    distance(task.sender, task.receiver) * (1 + task.order_cnt * uav.load_energy_penalty) +
                    distance(task.receiver, warehouse) * 1.0
            )

            # 动态安全阈值（剩余电量需满足总需求的120%）
            if uav.current_battery < energy_needed * 1.2:
                # 寻找可达充电站
                nearest_station = find_nearest_station(current_pos, charging_stations)
                to_station_dist = distance(current_pos, nearest_station.coordinates)

                # 二次校验是否可达
                if uav.current_battery < to_station_dist * 1.0:
                    print(f"无人机{uav_idx} 无法到达任何充电站")
                    return False

                # 模拟充电过程
                uav.current_battery -= to_station_dist * 1.0
                uav.current_battery = uav.max_battery  # 充满电
                current_pos = nearest_station.coordinates

                # 更新路径起点
                to_task_dist = distance(current_pos, task.sender)
                if uav.current_battery < to_task_dist * 1.0:
                    return False
                uav.current_battery -= to_task_dist * 1.0

            # ========== 时间窗口校验 ==========
            # 计算各阶段时间
            move_time = (distance(current_pos, task.sender) / uav.base_speed) * 3600
            task_time = (distance(task.sender, task.receiver) /
                         max(uav.base_speed - task.order_cnt * uav.load_speed_penalty, 1)) * 3600
            total_time = move_time + task_time

            # 校验时间窗口
            if current_time + total_time > task.dronetime_ts:
                print(f"无人机{uav_idx} 时间窗口冲突：{current_time} > {task.dronetime_ts}")
                return False
            current_time += total_time

            # 更新状态
            current_pos = task.receiver
            last_receiver = task.receiver
            uav.current_battery -= distance(task.sender, task.receiver) * \
                                   (1 + task.order_cnt * uav.load_energy_penalty)

        # 最终返回仓库校验
        return_energy = distance(current_pos, warehouse) * 1.0
        if uav.current_battery < return_energy:
            print(f"无人机{uav_idx} 无法返回仓库")
            return False

    return True


def parallel_vns_optimize(tasks: List[Task], K: int, warehouse: Tuple[float, float],
                          charging_stations: List[Tuple[float, float]],
                          speed: float = 50, load_speed_penalty: float = 0.5, load_energy_penalty: float = 0.1,
                          max_iter: int = 100) -> Tuple[List[List[Task]], List[UAV]]:
    print("\n开始并行优化...")
    start_time = time.time()
    with ThreadPoolExecutor() as executor:
        futures = [executor.submit(single_vns_process, tasks, K, warehouse, charging_stations, speed,
                                   load_speed_penalty, load_energy_penalty, max_iter)
                   for _ in range(4)]
        results = [f.result() for f in as_completed(futures)]

    best_solution = None
    best_distance = float('inf')
    for sol, uavs in results:
        current_dist = total_distance(sol, charging_stations, warehouse, uavs)
        if current_dist < best_distance:
            best_solution = sol
            best_distance = current_dist

    end_time = time.time()
    print(f"并行优化完成，耗时: {end_time - start_time:.2f} 秒")
    return best_solution, [UAV(i, speed, load_speed_penalty, load_energy_penalty) for i in range(K)]


def single_vns_process(tasks, K, warehouse, charging_stations, speed, load_speed_penalty, load_energy_penalty,
                       max_iter):
    def geo_cluster_init():
        from sklearn.cluster import KMeans
        points = [[task.sender[0], task.sender[1]] for task in tasks]
        kmeans = KMeans(n_clusters=K).fit(points)
        clusters = [[] for _ in range(K)]
        for task, label in zip(tasks, kmeans.labels_):
            clusters[label].append(task)
        return clusters

    uavs = [UAV(i, speed, load_speed_penalty, load_energy_penalty) for i in range(K)]
    current_solution = geo_cluster_init()
    best_solution = None
    best_distance = float('inf')

    for _ in range(max_iter):
        k = 1
        while k <= 2:
            if k == 1:
                new_solution = swap_neighborhood(current_solution)
            else:
                new_solution = insert_neighborhood(current_solution)

            if is_solution_feasible(new_solution, charging_stations, warehouse, uavs):
                new_distance = total_distance(new_solution, charging_stations, warehouse, uavs)
                if new_distance < best_distance:
                    best_solution = [tasks.copy() for tasks in new_solution]
                    best_distance = new_distance
                    current_solution = new_solution
                    k = 1
                    continue
            k += 1

    return (best_solution if best_solution is not None else current_solution, uavs)


def dynamic_task_adjustment(current_solution: List[List[Task]],
                            new_tasks: List[Task],
                            charging_stations: List[ChargingStation],
                            warehouse: Tuple[float, float],
                            uavs: List[UAV]) -> List[List[Task]]:
    """增强版动态调整，增加路径平滑度优化"""
    print("\n开始动态任务调整...")
    for task in new_tasks:
        min_cost = float('inf')
        best_uav_idx = -1
        best_insert_pos = -1

        for uav_idx, uav_tasks in enumerate(current_solution):
            uav = uavs[uav_idx]

            # 生成所有可能的插入位置
            for insert_pos in range(len(uav_tasks) + 1):
                # 计算插入后的新路径
                temp_tasks = uav_tasks.copy()
                temp_tasks.insert(insert_pos, task)

                # 计算路径成本变化（新增平滑度因子）
                cost_delta = 0.5
                if insert_pos > 0:
                    prev_receiver = uav_tasks[insert_pos - 1].receiver
                    cost_delta += distance(prev_receiver, task.sender) * 0.7  # 路径连续性权重
                if insert_pos < len(uav_tasks):
                    next_sender = uav_tasks[insert_pos].sender
                    cost_delta += distance(task.receiver, next_sender) * 0.7

                # 原有能耗成本
                energy_cost = calculate_single_uav_distance(temp_tasks, charging_stations, warehouse, uav)

                # 综合成本评估
                total_cost = energy_cost + cost_delta

                if total_cost < min_cost and energy_cost != float('inf'):
                    min_cost = total_cost
                    best_uav_idx = uav_idx
                    best_insert_pos = insert_pos

        if best_uav_idx != -1:
            current_solution[best_uav_idx].insert(best_insert_pos, task)
            print(f"任务 {task.task_id} 分配到无人机 {best_uav_idx}, 成本增量: {min_cost:.2f}km")
            # 实时更新无人机状态
            calculate_single_uav_distance(current_solution[best_uav_idx], charging_stations, warehouse,
                                          uavs[best_uav_idx])
        else:
            print(f"警告：任务 {task.task_id} 无法分配")

    print("动态任务调整完成。")
    return current_solution


def visualize_path(solution: List[List[Task]], uavs: List[UAV], charging_stations: List[ChargingStation],
                   original_tasks: List[Task], new_tasks: List[Task], warehouse: Tuple[float, float]):
    colors = ["#FF0000", "#00FF00", "#0000FF", "#FF00FF", "#00FFFF", "#FFA500"]
    gmap = gmplot.GoogleMapPlotter(warehouse[1], warehouse[0], 12)

    # 标记仓库和充电站
    gmap.marker(warehouse[1], warehouse[0], color='black', title='warehouse')
    for station in charging_stations:
        gmap.marker(station.coordinates[1], station.coordinates[0],
                    color='purple',
                    title=f'{station.id}')

    # 绘制任务点
    for task in original_tasks:
        gmap.marker(task.sender[1], task.sender[0], color='red', title=f"from{task.task_id}")
        gmap.marker(task.receiver[1], task.receiver[0], color='blue', title=f"to {task.task_id}")
    for task in new_tasks:
        gmap.marker(task.sender[1], task.sender[0], color='orange', title=f"from {task.task_id} ")
        gmap.marker(task.receiver[1], task.receiver[0], color='green', title=f"to {task.task_id} ")

    # 绘制无人机路径
    for uav_idx, uav_tasks in enumerate(solution):
        if not uav_tasks:
            continue

        color = colors[uav_idx % len(colors)]
        path = [warehouse]

        for task in uav_tasks:
            path.append(task.sender)
            path.append(task.receiver)

        # 绘制主路径
        lats = [p[1] for p in path]
        lngs = [p[0] for p in path]
        gmap.plot(lats, lngs, color=color, edge_width=2.5, title=f"无人机{uav_idx}")

        # 绘制充电路径
        for charge_path in uavs[uav_idx].charge_paths:
            gmap.plot(
                [charge_path['from'][1], charge_path['to_charge'].coordinates[1], charge_path['to_task'][1]],
                [charge_path['from'][0], charge_path['to_charge'].coordinates[0], charge_path['to_task'][0]],
                "#FFFF00", edge_width=2, linestyle="--", alpha=0.7
            )

    gmap.draw("optimized_paths.html")
    webbrowser.open("optimized_paths.html")


if __name__ == "__main__":
    input_file =r'F:\delivery_700_hotspots.csv'
    new_task_file = r'F:\new_tasks.csv'
    num_uavs = 4
    max_iterations = 1000
    load_speed_penalty = 0.5
    load_energy_penalty = 0.3

    # 读取任务并生成充电站
    tasks = read_tasks_from_csv(input_file)
    new_tasks = read_tasks_from_csv(new_task_file)
    all_tasks = tasks + new_tasks
    warehouse = calculate_warehouse(all_tasks)
    charging_stations = generate_charging_stations(all_tasks, n_clusters=10)

    print(f"仓库位置：({warehouse[0]:.6f}, {warehouse[1]:.6f})")
    print("充电站信息：")
    for station in charging_stations:
        print(f"充电站{station.id}: ({station.coordinates[0]:.6f}, {station.coordinates[1]:.6f})")

    # 优化路径
    start_time = time.time()
    optimal_solution, uavs = parallel_vns_optimize(
        tasks, num_uavs, warehouse, charging_stations,
        speed=30, load_speed_penalty=load_speed_penalty,
        load_energy_penalty=load_energy_penalty, max_iter=max_iterations
    )

    # 动态调整
    optimal_solution = dynamic_task_adjustment(optimal_solution, new_tasks, charging_stations, warehouse, uavs)

    # 结果分析
    total_dist = 0.0
    for uav_idx, uav in enumerate(uavs):
        uav.current_battery = uav.max_battery
        uav.charge_log.clear()
        dist = calculate_single_uav_distance(optimal_solution[uav_idx], charging_stations, warehouse, uav)
        total_dist += dist
        print(
            f"无人机 {uav_idx}: 任务数 {len(optimal_solution[uav_idx])} "
            f"充电次数 {len(uav.charge_log)} "
            f"飞行距离 {uav.total_distance:.2f}km"
        )

    end_time = time.time()
    print(f"\n总优化及调整耗时：{end_time - start_time:.2f}秒")
    print(f"最终总飞行距离：{total_dist:.2f}km")

    # 输出充电日志示例
    print("\n示例充电记录：")
    for uav_idx, uav in enumerate(uavs):
        if uav.charge_log:
            print(f"无人机 {uav_idx} 的充电记录：")
            for log in uav.charge_log[:2]:  # 显示前两次充电
                print(f"  · 在 {log[0]} {log[1]}")

    # 可视化最终路径
    visualize_path(optimal_solution, uavs, charging_stations, tasks, new_tasks, warehouse)

