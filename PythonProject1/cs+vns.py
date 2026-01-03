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
from sklearn.cluster import KMeans  # 新增聚类库


class UAV:
    def __init__(self, uid, speed=50, load_speed_penalty=0.5, load_energy_penalty=0.1):
        self.id = uid
        self.base_speed = speed  # 基础速度（km/h）
        self.load_speed_penalty = load_speed_penalty  # 每单位负载减少的速度
        self.load_energy_penalty = load_energy_penalty  # 每单位负载增加的电量消耗/km
        self.max_battery = 30  # 最大电量（km）
        self.current_battery = 30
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

def calculate_warehouse(tasks: List[Task]) -> Tuple[float, float]:
    """计算所有任务点的平均位置作为仓库坐标"""
    all_points = [p for task in tasks for p in [task.sender, task.receiver]]
    return (
        np.mean([p[0] for p in all_points]),  # 平均纬度
        np.mean([p[1] for p in all_points])   # 平均经度
    )

def generate_charging_stations(tasks: List[Task], n_clusters=10) -> List[Tuple[float, float]]:
    all_points = [p for task in tasks for p in [task.sender, task.receiver]]
    points_array = np.array([[p[0], p[1]] for p in all_points])
    kmeans = KMeans(n_clusters=n_clusters, random_state=0).fit(points_array)
    return [tuple(center) for center in kmeans.cluster_centers_]


def distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def find_nearest_station(position: Tuple[float, float], stations: List[Tuple[float, float]]) -> Tuple[float, float]:
    return min(stations, key=lambda s: distance(position, s))


def calculate_single_uav_distance(uav_tasks: List[Task], charging_stations: List[Tuple[float, float]],
                                  warehouse: Tuple[float, float], uav: UAV) -> float:
    total_dist = 0.0
    current_pos = warehouse
    uav.current_battery = uav.max_battery
    uav.current_load = 0
    current_time = 0.0
    uav.charge_log.clear()
    uav.charge_paths.clear()

    # 假定任务列表已按 dronetime_ts 排序
    for i, task in enumerate(uav_tasks):
        # 约束1: 确保任务在 otime 之后开始
        if current_time < task.otime.timestamp():
            current_time = task.otime.timestamp()

        # ----- 飞往任务起点（无负载）-----
        to_sender_dist = distance(current_pos, task.sender)
        energy_used_to_sender = to_sender_dist * 1.0  # 基础能耗
        time_to_sender = (to_sender_dist / uav.base_speed) * 3600
        arrival_at_sender_time = current_time + time_to_sender

        # 电量检查（考虑安全裕量）
        if uav.current_battery < energy_used_to_sender + 0.2 * uav.max_battery:
            # 寻找最近的充电站
            nearest_station = find_nearest_station(current_pos, charging_stations)
            to_charge_dist = distance(current_pos, nearest_station)

            # 检查能否到达充电站
            if uav.current_battery < to_charge_dist * 1.0:
                return float('inf')  # 无法到达充电站

            # 执行充电操作
            total_dist += to_charge_dist
            uav.current_battery -= to_charge_dist * 1.0
            charge_amount = uav.max_battery - uav.current_battery
            charge_time = charge_amount * 600  # 充电时间（秒）

            uav.charge_log.append((
                datetime.fromtimestamp(current_time).strftime("%Y/%m/%d %H:%M:%S"),
                f"充电 {charge_amount:.1f}km 在({nearest_station[0]:.2f}, {nearest_station[1]:.2f})"
            ))

            # 更新时间（飞到充电站+充电时间）
            current_time += (to_charge_dist / uav.base_speed) * 3600 + charge_time
            uav.current_battery = uav.max_battery
            current_pos = nearest_station

            # 从充电站飞往任务起点
            to_sender_dist = distance(nearest_station, task.sender)
            energy_used_to_sender = to_sender_dist * 1.0
            time_to_sender = (to_sender_dist / uav.base_speed) * 3600

            # 重新计算到达起点时间
            arrival_at_sender_time = current_time + time_to_sender

            if uav.current_battery < energy_used_to_sender:
                return float('inf')

            total_dist += to_sender_dist
            uav.current_battery -= energy_used_to_sender

            uav.charge_paths.append({
                'from': current_pos,
                'to_charge': nearest_station,
                'to_task': task.sender
            })
            current_pos = task.sender
        else:
            # 正常飞往起点
            total_dist += to_sender_dist
            uav.current_battery -= energy_used_to_sender
            current_pos = task.sender

        # 约束2: 检查到达起点时间是否≤当前任务的dronetime
        if arrival_at_sender_time > task.dronetime_ts:
            return float('inf')

        # 更新当前时间为到达起点的时间
        current_time = arrival_at_sender_time

        # ----- 执行任务（带负载）-----
        uav.current_load = task.order_cnt
        task_dist = distance(task.sender, task.receiver)
        adjusted_speed = max(uav.base_speed - uav.current_load * uav.load_speed_penalty, 1.0)
        energy_used_task = task_dist * (1 + uav.current_load * uav.load_energy_penalty)
        time_task = (task_dist / adjusted_speed) * 3600

        # 检查总电量是否足够
        if uav.current_battery < energy_used_task:
            return float('inf')

        # 更新状态
        total_dist += task_dist
        uav.current_battery -= energy_used_task
        current_time += time_task
        current_pos = task.receiver
        uav.current_load = 0
        uav.last_end_time = current_time

        # 约束3: 检查下一个任务的 dronetime 是否能被满足
        if i < len(uav_tasks) - 1:
            next_task = uav_tasks[i+1]
            if current_time > next_task.dronetime_ts:
                return float('inf')

    # 最后返回仓库（无负载）
    return_dist = distance(current_pos, warehouse)
    if uav.current_battery < return_dist * 1.0:
        return float('inf')
    total_dist += return_dist
    uav.total_distance = total_dist
    return total_dist


def total_distance(solution: List[List[Task]], charging_stations: List[Tuple[float, float]],
                   warehouse: Tuple[float, float], uavs: List[UAV]) -> float:
    for uav in uavs:
        uav.current_battery = uav.max_battery
        uav.last_end_time = 0.0
        uav.charge_log.clear()
        uav.charge_paths.clear()

    return sum(calculate_single_uav_distance(uav_tasks, charging_stations, warehouse, uavs[i])
               for i, uav_tasks in enumerate(solution))


def generate_initial_solution(tasks: List[Task], K: int) -> List[List[Task]]:
    # 按 dronetime_ts 排序，确保任务时间窗口顺序
    sorted_tasks = sorted(tasks, key=lambda t: t.dronetime_ts)
    return [sorted_tasks[i::K] for i in range(K)]


def swap_neighborhood(solution: List[List[Task]]) -> List[List[Task]]:
    # 对每个无人机任务列表先按 dronetime 排序
    new_solution = [sorted(uav_tasks.copy(), key=lambda t: t.dronetime_ts) for uav_tasks in solution]
    if len(new_solution) < 2:
        return new_solution

    uav1, uav2 = random.sample(range(len(new_solution)), 2)
    if len(new_solution[uav1]) == 0 or len(new_solution[uav2]) == 0:
        return new_solution

    i = random.randint(0, len(new_solution[uav1]) - 1)
    j = random.randint(0, len(new_solution[uav2]) - 1)
    new_solution[uav1][i], new_solution[uav2][j] = new_solution[uav2][j], new_solution[uav1][i]
    # 交换后重新排序
    new_solution[uav1].sort(key=lambda t: t.dronetime_ts)
    new_solution[uav2].sort(key=lambda t: t.dronetime_ts)
    return new_solution


def insert_neighborhood(solution: List[List[Task]]) -> List[List[Task]]:
    new_solution = [sorted(uav_tasks.copy(), key=lambda t: t.dronetime_ts) for uav_tasks in solution]
    non_empty_uavs = [i for i, tasks in enumerate(new_solution) if len(tasks) > 0]
    if not non_empty_uavs:
        return new_solution

    src_uav = random.choice(non_empty_uavs)
    src_idx = random.randint(0, len(new_solution[src_uav]) - 1)
    task = new_solution[src_uav].pop(src_idx)
    dest_uav = random.randint(0, len(new_solution) - 1)
    dest_pos = random.randint(0, len(new_solution[dest_uav]))
    new_solution[dest_uav].insert(dest_pos, task)
    # 插入后重新排序
    new_solution[dest_uav].sort(key=lambda t: t.dronetime_ts)
    return new_solution


def is_solution_feasible(solution: List[List[Task]], charging_stations: List[Tuple[float, float]],
                         warehouse: Tuple[float, float], uavs: List[UAV]) -> bool:
    for uav_idx, uav_tasks in enumerate(solution):
        # 确保任务列表按 dronetime 排序
        uav_tasks = sorted(uav_tasks, key=lambda t: t.dronetime_ts)
        uav = uavs[uav_idx]
        uav.current_battery = uav.max_battery
        uav.current_load = 0
        current_pos = warehouse
        current_time = 0.0

        for i, task in enumerate(uav_tasks):
            # 约束1: 确保任务在 otime 之后开始
            if current_time < task.otime.timestamp():
                current_time = task.otime.timestamp()

            # 飞往 sender（无负载）
            to_sender_dist = distance(current_pos, task.sender)
            energy_needed = to_sender_dist * 1.0
            time_needed = (to_sender_dist / uav.base_speed) * 3600
            arrival_at_sender_time = current_time + time_needed

            # 电量不足时寻找充电站
            if uav.current_battery < energy_needed:
                nearest_station = find_nearest_station(current_pos, charging_stations)
                to_charge_dist = distance(current_pos, nearest_station)
                if uav.current_battery < to_charge_dist * 1.0:
                    return False

                # 充电逻辑
                time_to_charge = (to_charge_dist / uav.base_speed) * 3600
                charge_time = (uav.max_battery - uav.current_battery) * 600
                current_time += time_to_charge + charge_time
                current_pos = nearest_station
                uav.current_battery = uav.max_battery

                # 重新计算从充电站到sender
                to_sender_dist = distance(nearest_station, task.sender)
                energy_needed = to_sender_dist * 1.0
                time_needed = (to_sender_dist / uav.base_speed) * 3600

                # 重新计算到达时间
                arrival_at_sender_time = current_time + time_needed

                if uav.current_battery < energy_needed:
                    return False

            # 约束2: 检查到达起点时间是否≤当前任务的dronetime
            if arrival_at_sender_time > task.dronetime_ts:
                return False

            # 更新能量和位置（到达sender）
            uav.current_battery -= energy_needed
            current_pos = task.sender
            current_time = arrival_at_sender_time

            # 执行任务（带负载）
            task_dist = distance(task.sender, task.receiver)
            adjusted_speed = max(uav.base_speed - task.order_cnt * uav.load_speed_penalty, 1.0)
            energy_needed_task = task_dist * (1 + task.order_cnt * uav.load_energy_penalty)
            time_needed_task = (task_dist / adjusted_speed) * 3600

            if uav.current_battery < energy_needed_task:
                return False

            # 更新状态（完成任务）
            uav.current_battery -= energy_needed_task
            current_time += time_needed_task
            current_pos = task.receiver
            uav.last_end_time = current_time

            # 约束3: 检查下一个任务的 dronetime 是否能被满足
            if i < len(uav_tasks) - 1:
                next_task = uav_tasks[i+1]
                if current_time > next_task.dronetime_ts:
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
        if sol is not None:  # 确保解不为 None
            current_dist = total_distance(sol, charging_stations, warehouse, uavs)
            if current_dist < best_distance:
                best_solution = sol
                best_distance = current_dist

    # 如果所有线程都没有找到解，返回初始解
    if best_solution is None:
        uavs = [UAV(i, speed, load_speed_penalty, load_energy_penalty) for i in range(K)]
        best_solution = generate_initial_solution(tasks, K)

    end_time = time.time()
    print(f"并行优化完成，耗时: {end_time - start_time:.2f} 秒")
    return best_solution, [UAV(i, speed, load_speed_penalty, load_energy_penalty) for i in range(K)]


def single_vns_process(tasks, K, warehouse, charging_stations, speed, load_speed_penalty, load_energy_penalty,
                       max_iter):
    uavs = [UAV(i, speed, load_speed_penalty, load_energy_penalty) for i in range(K)]
    current_solution = generate_initial_solution(tasks, K)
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


def dynamic_task_adjustment(current_solution: List[List[Task]], new_tasks: List[Task],
                            charging_stations: List[Tuple[float, float]], warehouse: Tuple[float, float],
                            uavs: List[UAV]) -> List[List[Task]]:
    print("\n开始动态任务调整...")
    unassigned_tasks = []  # 用于记录无法分配的任务

    for task in new_tasks:
        min_cost = float('inf')
        best_uav_idx = -1
        best_reason = ""  # 用于记录无法分配的原因

        for uav_idx, uav_tasks in enumerate(current_solution):
            # 保证任务列表按 dronetime 排序
            uav_tasks = sorted(uav_tasks, key=lambda t: t.dronetime_ts)
            uav = uavs[uav_idx]
            if not uav_tasks:
                last_pos = warehouse
                last_time = 0.0
            else:
                last_task = uav_tasks[-1]
                last_pos = last_task.receiver
                last_time = uav.last_end_time

            # 约束1: 确保任务在 otime 之后开始
            if last_time < task.otime.timestamp():
                last_time = task.otime.timestamp()

            # 飞往 sender 的能耗和时间（无负载）
            to_sender_dist = distance(last_pos, task.sender)
            energy_to_sender = to_sender_dist * 1.0
            time_to_sender = (to_sender_dist / uav.base_speed) * 3600
            arrival_at_sender_time = last_time + time_to_sender

            # 约束2: 先检查不充电情况下是否满足时间约束
            if arrival_at_sender_time > task.dronetime_ts:
                if best_reason == "":
                    best_reason = "无法在dronetime前到达起点"
                continue  # 跳过不可行分配

            # 检查是否需要中途充电
            if uav.current_battery < energy_to_sender:
                nearest_station = find_nearest_station(last_pos, charging_stations)
                to_charge_dist = distance(last_pos, nearest_station)
                energy_to_charge = to_charge_dist * 1.0

                if uav.current_battery < energy_to_charge:
                    if best_reason == "":
                        best_reason = "电量不足到达充电站"
                    continue  # 跳过不可行分配

                time_to_charge = (to_charge_dist / uav.base_speed) * 3600
                charge_time = (uav.max_battery - (uav.current_battery - energy_to_charge)) * 600

                # 更新充电后状态
                battery_after_charge = uav.max_battery
                arrival_time_at_station = last_time + time_to_charge
                departure_time_from_station = arrival_time_at_station + charge_time

                # 重新计算从充电站到sender的时间和能耗
                to_sender_dist = distance(nearest_station, task.sender)
                energy_to_sender = to_sender_dist * 1.0
                time_to_sender = (to_sender_dist / uav.base_speed) * 3600
                arrival_at_sender_time = departure_time_from_station + time_to_sender

                # 充电后再次检查时间约束
                if arrival_at_sender_time > task.dronetime_ts:
                    if best_reason == "":
                        best_reason = "充电后仍无法在dronetime前到达起点"
                    continue  # 跳过不可行分配

                # 更新电量和时间状态（用于后续计算）
                last_time = departure_time_from_station
                uav.current_battery = battery_after_charge - energy_to_charge
            else:
                uav.current_battery -= energy_to_sender

            # 执行任务的能耗和时间（带负载）
            task_dist = distance(task.sender, task.receiver)
            adjusted_speed = max(uav.base_speed - task.order_cnt * uav.load_speed_penalty, 1.0)
            energy_task = task_dist * (1 + task.order_cnt * uav.load_energy_penalty)
            time_task = (task_dist / adjusted_speed) * 3600
            completion_time = arrival_at_sender_time + time_task

            # 检查电量是否足够完成任务
            if uav.current_battery >= energy_task:
                cost_increase = to_sender_dist + task_dist * (1 + task.order_cnt * 0.1)
                if cost_increase < min_cost:
                    min_cost = cost_increase
                    best_uav_idx = uav_idx
                    best_reason = "成功分配"
            else:
                if best_reason == "":
                    best_reason = "电量不足完成任务"

        if best_uav_idx != -1:
            print(f"任务 {task.task_id} 分配到无人机 {best_uav_idx}, 成本增量: {min_cost:.2f}km")
            current_solution[best_uav_idx].append(task)
            # 插入后重新排序以维护时间顺序
            current_solution[best_uav_idx].sort(key=lambda t: t.dronetime_ts)
            # 重新计算整个路径
            uavs[best_uav_idx].current_battery = uavs[best_uav_idx].max_battery  # 重置电量
            calculate_single_uav_distance(current_solution[best_uav_idx], charging_stations, warehouse, uavs[best_uav_idx])
        else:
            print(f"任务 {task.task_id} 无法分配，原因: {best_reason}")
            unassigned_tasks.append(task)

    print("动态任务调整完成。")
    if unassigned_tasks:
        print("以下任务无法分配：")
        for task in unassigned_tasks:
            print(f"任务 {task.task_id} 的时间窗口：[{task.otime.strftime('%Y/%m/%d %H:%M')}, {task.dronetime.strftime('%Y/%m/%d %H:%M')}]")
    return current_solution

def visualize_path(solution: List[List[Task]], uavs: List[UAV], charging_stations: List[Tuple[float, float]],
                   original_tasks: List[Task], new_tasks: List[Task], warehouse: Tuple[float, float]):
    colors = ["#FF0000", "#00FF00", "#0000FF", "#FF00FF", "#00FFFF", "#FFA500"]
    gmap = gmplot.GoogleMapPlotter(warehouse[1], warehouse[0], 12)

    # 标记仓库和充电站
    gmap.marker(warehouse[1], warehouse[0], color='black', title='仓库')
    for station in charging_stations:
        gmap.marker(station[1], station[0], color='purple', title='充电站')

    # 绘制任务点
    for task in original_tasks:
        gmap.marker(task.sender[1], task.sender[0], color='red',
                   title=f"from{task.task_id}\notime: {task.otime.strftime('%H:%M')}")
        gmap.marker(task.receiver[1], task.receiver[0], color='blue',
                   title=f"to {task.task_id}\ndronetime: {task.dronetime.strftime('%H:%M')}")
    for task in new_tasks:
        gmap.marker(task.sender[1], task.sender[0], color='orange',
                   title=f"from {task.task_id} \notime: {task.otime.strftime('%H:%M')}")
        gmap.marker(task.receiver[1], task.receiver[0], color='green',
                   title=f"to {task.task_id} \ndronetime: {task.dronetime.strftime('%H:%M')}")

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
                [charge_path['from'][1], charge_path['to_charge'][1], charge_path['to_task'][1]],
                [charge_path['from'][0], charge_path['to_charge'][0], charge_path['to_task'][0]],
                "#FFFF00", edge_width=2, linestyle="--", alpha=0.7
            )

    gmap.draw("optimized_paths.html")
    webbrowser.open("optimized_paths.html")

if __name__ == "__main__":
    input_file = r'F:\delivery_700_hotspots.csv'
    new_task_file = r'F:\new_tasks.csv'
    num_uavs = 4
    max_iterations = 800
    load_speed_penalty = 0.5
    load_energy_penalty = 0.1

    # 读取任务并生成充电站
    tasks = read_tasks_from_csv(input_file)
    new_tasks = read_tasks_from_csv(new_task_file)
    all_tasks = tasks + new_tasks
    warehouse = calculate_warehouse(all_tasks)
    charging_stations = generate_charging_stations(all_tasks, n_clusters=10)

    print(f"仓库位置：({warehouse[0]:.6f}, {warehouse[1]:.6f})")
    print("充电站位置：")
    for i, (x, y) in enumerate(charging_stations):
        print(f"充电站{i + 1}: ({x:.6f}, {y:.6f})")

    # 优化路径
    start_time = time.time()
    optimal_solution, uavs = parallel_vns_optimize(
        tasks, num_uavs, warehouse, charging_stations,
        speed=50, load_speed_penalty=load_speed_penalty,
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
