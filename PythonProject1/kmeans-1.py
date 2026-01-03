import math
import numpy as np
import csv
import gmplot
import webbrowser
import time
import random
from datetime import datetime
from typing import List, Tuple
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


class UAV:
    def __init__(self, uid, speed=75):
        self.id = uid
        self.speed = speed
        self.max_battery = 28.0  # 最大电量（km）
        self.current_battery = 28.0  # 改为浮点数
        self.route = []  # 存储任务ID序列
        self.total_distance = 0.0
        self.last_end_time = 0.0  # 初始化为时间戳0
        self.charge_log = []  # 用于优化过程中的临时充电记录
        self.actual_charge_log = []  # 实际执行过程中的充电记录
        self.charge_paths = []  # 充电路径坐标
        self.infeasible_reason = ""  # 记录路径不可行的原因
        self.charge_time_per_km = 60  # 每公里充电时间（秒）


class Task:
    def __init__(self, task_id, sender_X, sender_Y, receiver_X, receiver_Y, otime, dronetime):
        self.task_id = int(task_id)
        self.sender = (float(sender_X), float(sender_Y))
        self.receiver = (float(receiver_X), float(receiver_Y))
        self.otime = datetime.strptime(otime.strip(), "%Y/%m/%d %H:%M")
        self.dronetime = datetime.strptime(dronetime.strip(), "%Y/%m/%d %H:%M")
        self.dronetime_ts = self.dronetime.timestamp()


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
                dronetime=row['dronetime']
            ))
    return tasks


def calculate_warehouse(tasks: List[Task]) -> Tuple[float, float]:
    """计算仓库位置（所有任务点的中心点）"""
    all_points = [p for task in tasks for p in [task.sender, task.receiver]]
    x_coords = [p[0] for p in all_points]
    y_coords = [p[1] for p in all_points]
    return (float(np.mean(x_coords)), float(np.mean(y_coords)))


def distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """使用Haversine公式计算两个经纬度点之间的实际距离（单位：千米）"""
    # 提取经度和纬度
    lon1, lat1 = p1[0], p1[1]
    lon2, lat2 = p2[0], p2[1]

    # 经度和纬度转换为弧度
    lon1, lat1 = math.radians(lon1), math.radians(lat1)
    lon2, lat2 = math.radians(lon2), math.radians(lat2)

    # Haversine公式
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    c = 2 * math.asin(math.sqrt(a))
    r = 6371  # 地球平均半径，单位为千米

    return c * r


def calculate_single_uav_distance(uav_tasks: List[Task], warehouse: Tuple[float, float],
                                  charging_stations: List[Tuple[float, float]], uav: UAV) -> float:
    total_dist = 0.0
    current_pos = warehouse
    uav.current_battery = uav.max_battery  # 重置电量
    current_time = 0.0  # 使用局部变量跟踪时间
    uav.infeasible_reason = ""  # 重置不可行原因
    uav.route = []  # 重置路径记录
    uav.actual_charge_log.clear()  # 重置充电记录
    uav.charge_paths.clear()  # 重置充电路径

    # 按配送开始时间排序
    sorted_tasks = sorted(uav_tasks, key=lambda t: t.dronetime_ts)

    for i, task in enumerate(sorted_tasks):
        # 计算到任务起点的距离
        to_sender_dist = distance(current_pos, task.sender)
        # 计算任务执行距离
        task_execution_dist = distance(task.sender, task.receiver)
        # 计算总任务距离
        total_task_dist = to_sender_dist + task_execution_dist

        # 检查电量是否足够
        if uav.current_battery < total_task_dist + 0.2 * uav.max_battery:
            # 找到最近的充电站
            nearest_station, return_dist = find_nearest_charging_station(current_pos, charging_stations)
            if uav.current_battery < return_dist:
                uav.infeasible_reason = f"执行任务{task.task_id}时电量不足以返回最近的充电站。当前电量:{uav.current_battery:.2f}km, 需要:{return_dist:.2f}km"
                return float('inf')  # 无法返回，路径无效

            # 执行充电操作
            total_dist += return_dist  # 添加返回充电站的距离
            uav.current_battery -= return_dist
            charge_amount = uav.max_battery - uav.current_battery
            charge_time = charge_amount * uav.charge_time_per_km  # 充电时间（秒）

            # 记录充电日志
            uav.actual_charge_log.append((
                datetime.fromtimestamp(current_time).strftime("%Y/%m/%d %H:%M:%S"),
                f"在充电站充电 {charge_amount:.1f}km"
            ))

            # 更新状态
            uav.current_battery = uav.max_battery
            total_dist += distance(nearest_station, task.sender)  # 添加从充电站到任务起点的距离
            current_time += (return_dist / uav.speed) * 3600 + charge_time
            current_pos = nearest_station

            # 记录充电路径
            uav.charge_paths.append({
                'from': current_pos,
                'to_station': nearest_station,
                'to_task': task.sender
            })
        else:
            # 直接飞往任务起点
            total_dist += to_sender_dist

        # 确保不早于下单时间
        otime_ts = task.otime.timestamp()
        if current_time < otime_ts:
            current_time = otime_ts

        # 执行任务
        task_time = (task_execution_dist / uav.speed) * 3600
        total_dist += task_execution_dist  # 添加任务执行距离
        uav.current_battery -= total_task_dist
        current_time += task_time
        current_pos = task.receiver

        # 更新无人机最后时间
        uav.last_end_time = current_time

        # 记录已完成的任务
        uav.route.append(task.task_id)

    # 最后返回仓库
    return_dist = distance(current_pos, warehouse)
    if uav.current_battery < return_dist:
        # 如果电量不足，需要先充电
        nearest_station, charge_dist = find_nearest_charging_station(current_pos, charging_stations)
        if uav.current_battery < charge_dist:
            uav.infeasible_reason = f"最后任务完成后电量不足以返回最近的充电站。当前电量:{uav.current_battery:.2f}km, 需要:{charge_dist:.2f}km"
            return float('inf')

        # 记录充电日志
        charge_amount = uav.max_battery - (uav.current_battery - charge_dist)
        charge_time = charge_amount * uav.charge_time_per_km
        uav.actual_charge_log.append((
            datetime.fromtimestamp(current_time).strftime("%Y/%m/%d %H:%M:%S"),
            f"在充电站充电 {charge_amount:.1f}km"
        ))

        # 更新状态
        total_dist += charge_dist + distance(nearest_station, warehouse)
        current_time += (charge_dist / uav.speed) * 3600 + charge_time
        current_pos = warehouse
    else:
        total_dist += return_dist

    return total_dist


def calculate_total_distance(solution: List[List[Task]], warehouse: Tuple[float, float], uavs: List[UAV],
                             charging_stations: List[Tuple[float, float]]) -> float:
    """计算所有无人机的总飞行距离"""
    # 重置所有无人机的充电记录
    for uav in uavs:
        uav.charge_log.clear()
        uav.charge_paths.clear()
        uav.actual_charge_log.clear()

    return sum(calculate_single_uav_distance(uav_tasks, warehouse, charging_stations, uavs[i]) for i, uav_tasks in
               enumerate(solution))


def generate_initial_solution(tasks: List[Task], K: int, warehouse: Tuple[float, float], uavs: List[UAV],
                              uav_states: List[dict], charging_stations: List[Tuple[float, float]]) -> List[List[Task]]:
    # 按 dronetime 排序任务
    sorted_tasks = sorted(tasks, key=lambda x: x.dronetime_ts)
    uav_tasks = [[] for _ in range(K)]

    # 初始化UAV状态
    for uav_idx in range(K):
        uav_states[uav_idx] = {
            'current_pos': warehouse,
            'current_time': 0.0,
            'current_battery': uavs[uav_idx].max_battery,
            'task_sequence': [],
            'needs_charging': False,
            'last_task_end_time': 0.0
        }

    # 前K个任务分配给前K架无人机
    for i in range(min(K, len(sorted_tasks))):
        uav_tasks[i].append(sorted_tasks[i])
        # 更新无人机状态
        task = sorted_tasks[i]
        task_dist = distance(warehouse, task.sender) + distance(task.sender, task.receiver)
        task_time = (task_dist / uavs[i].speed) * 3600  # 计算任务执行时间

        # 等待到下单时间
        if uav_states[i]['current_time'] < task.otime.timestamp():
            uav_states[i]['current_time'] = task.otime.timestamp()

        # 从当前位置飞往任务起点
        to_sender_dist = distance(warehouse, task.sender)
        to_sender_time = (to_sender_dist / uavs[i].speed) * 3600
        arrival_time = uav_states[i]['current_time'] + to_sender_time

        # 执行任务
        completion_time = arrival_time + task_time

        uav_states[i].update({
            'current_pos': task.receiver,
            'current_time': completion_time,  # 更新为任务完成时间
            'current_battery': uavs[i].max_battery - task_dist,
            'task_sequence': [task],
            'needs_charging': False,
            'last_task_end_time': completion_time
        })

    # 剩余任务分配给距离最近的无人机
    remaining_tasks = sorted_tasks[K:]
    for task in remaining_tasks:
        min_total_time = float('inf')
        best_uav_idx = -1
        task_assigned = False

        # 第一次验证：寻找最佳无人机
        for uav_idx in range(K):
            current_pos = uav_states[uav_idx]['current_pos']
            current_time = uav_states[uav_idx]['current_time']
            current_battery = uav_states[uav_idx]['current_battery']

            # 计算到任务起点的距离
            to_sender_dist = distance(current_pos, task.sender)
            task_dist = to_sender_dist + distance(task.sender, task.receiver)

            # 检查电量是否足够
            needs_charging = current_battery < task_dist + 0.2 * uavs[uav_idx].max_battery
            if needs_charging:
                # 需要充电
                nearest_station, return_dist = find_nearest_charging_station(current_pos, charging_stations)
                if current_battery < return_dist:
                    continue  # 电量不足以返回最近的充电站，跳过这个无人机

                # 计算充电后的总时间
                charge_amount = uavs[uav_idx].max_battery - (current_battery - return_dist)
                charge_time = charge_amount * uavs[uav_idx].charge_time_per_km
                total_time = current_time + (return_dist / uavs[uav_idx].speed) * 3600 + charge_time + (
                        distance(nearest_station, task.sender) / uavs[uav_idx].speed) * 3600
            else:
                # 电量足够，直接计算总时间
                total_time = current_time + (to_sender_dist / uavs[uav_idx].speed) * 3600

            # 确保不早于下单时间
            if total_time < task.otime.timestamp():
                total_time = task.otime.timestamp() + (to_sender_dist / uavs[uav_idx].speed) * 3600

            # 检查是否能在截止时间前到达
            if total_time > task.dronetime_ts:
                continue

            # 选择总时间最小的无人机
            if total_time < min_total_time:
                min_total_time = total_time
                best_uav_idx = uav_idx

        # 如果找到了合适的无人机
        if best_uav_idx != -1:
            current_pos = uav_states[best_uav_idx]['current_pos']
            current_battery = uav_states[best_uav_idx]['current_battery']
            current_time = uav_states[best_uav_idx]['current_time']
            task_dist = distance(current_pos, task.sender) + distance(task.sender, task.receiver)
            task_time = (task_dist / uavs[best_uav_idx].speed) * 3600

            # 第二次验证：执行充电操作
            if current_battery < task_dist + 0.2 * uavs[best_uav_idx].max_battery:
                nearest_station, return_dist = find_nearest_charging_station(current_pos, charging_stations)
                charge_amount = uavs[best_uav_idx].max_battery - (current_battery - return_dist)
                charge_time = charge_amount * uavs[best_uav_idx].charge_time_per_km

                # 更新状态（充电）
                uav_states[best_uav_idx].update({
                    'current_pos': nearest_station,
                    'current_time': current_time + (return_dist / uavs[best_uav_idx].speed) * 3600 + charge_time,
                    'current_battery': uavs[best_uav_idx].max_battery,
                    'needs_charging': False
                })

                # 更新当前状态变量
                current_time = uav_states[best_uav_idx]['current_time']
                current_battery = uavs[best_uav_idx].max_battery
                current_pos = nearest_station

                # 记录充电日志
                uavs[best_uav_idx].actual_charge_log.append((
                    datetime.fromtimestamp(current_time).strftime("%Y/%m/%d %H:%M:%S"),
                    f"在充电站充电 {charge_amount:.1f}km"
                ))

            # 等待到下单时间
            if current_time < task.otime.timestamp():
                current_time = task.otime.timestamp()

            # 分配任务
            uav_tasks[best_uav_idx].append(task)
            task_assigned = True

            # 从当前位置飞往任务起点
            to_sender_dist = distance(current_pos, task.sender)
            to_sender_time = (to_sender_dist / uavs[best_uav_idx].speed) * 3600
            arrival_time = current_time + to_sender_time

            # 执行任务
            completion_time = arrival_time + task_time

            # 更新无人机状态（执行任务）
            uav_states[best_uav_idx].update({
                'current_pos': task.receiver,
                'current_time': completion_time,
                'current_battery': current_battery - task_dist,
                'task_sequence': uav_states[best_uav_idx]['task_sequence'] + [task],
                'needs_charging': False,
                'last_task_end_time': completion_time
            })

        if not task_assigned:
            print(f"警告：任务 {task.task_id} 无法分配给任何无人机，原因：")
            print(f"  1. 所有无人机电量不足且无法在充电后按时到达，或")
            print(f"  2. 所有无人机都无法在截止时间 {task.dronetime.strftime('%Y/%m/%d %H:%M:%S')} 前到达任务起点")

    return uav_tasks


def is_solution_feasible(solution: List[List[Task]], warehouse: Tuple[float, float], uavs: List[UAV],
                         charging_stations: List[Tuple[float, float]]) -> bool:
    # 每次检查前重置无人机状态,但保留充电记录
    for uav in uavs:
        uav.current_battery = uav.max_battery
        uav.last_end_time = 0.0
        uav.charge_log.clear()
        uav.charge_paths.clear()

    # 检查每个无人机的路径
    for uav_idx, uav_tasks in enumerate(solution):
        if not uav_tasks:
            continue

        current_pos = warehouse
        current_time = 0.0
        current_battery = uavs[uav_idx].max_battery

        for task in uav_tasks:
            # 计算到任务起点的距离
            to_sender_dist = distance(current_pos, task.sender)
            task_dist = to_sender_dist + distance(task.sender, task.receiver)

            # 检查电量是否足够
            if current_battery < task_dist + 0.2 * uavs[uav_idx].max_battery:
                # 需要充电
                nearest_station, return_dist = find_nearest_charging_station(current_pos, charging_stations)
                if current_battery < return_dist:
                    uavs[
                        uav_idx].infeasible_reason = f"执行任务{task.task_id}时电量不足以返回最近的充电站。当前电量:{current_battery:.2f}km, 需要:{return_dist:.2f}km"
                    return False

                # 计算充电后的总时间
                charge_amount = uavs[uav_idx].max_battery - (current_battery - return_dist)
                charge_time = charge_amount * uavs[uav_idx].charge_time_per_km
                total_time = current_time + (return_dist / uavs[uav_idx].speed) * 3600 + charge_time + (
                        distance(nearest_station, task.sender) / uavs[uav_idx].speed) * 3600
            else:
                # 电量足够，直接计算总时间
                total_time = current_time + (to_sender_dist / uavs[uav_idx].speed) * 3600

            # 确保不早于下单时间
            if total_time < task.otime.timestamp():
                total_time = task.otime.timestamp() + (to_sender_dist / uavs[uav_idx].speed) * 3600

            # 检查是否能在截止时间前到达
            if total_time > task.dronetime_ts:
                arrive_time = datetime.fromtimestamp(total_time).strftime("%Y/%m/%d %H:%M:%S")
                deadline_time = datetime.fromtimestamp(task.dronetime_ts).strftime("%Y/%m/%d %H:%M:%S")
                uavs[
                    uav_idx].infeasible_reason = f"任务{task.task_id}到达时间({arrive_time})超过了截止时间({deadline_time})"
                return False

            # 执行任务
            task_time = (task_dist / uavs[uav_idx].speed) * 3600

            # 更新状态
            current_time = total_time + task_time
            current_battery -= task_dist
            current_pos = task.receiver

            # 更新最后时间
            uavs[uav_idx].last_end_time = current_time

        # 检查是否能返回仓库
        return_dist = distance(current_pos, warehouse)
        if current_battery < return_dist:
            # 如果电量不足，需要先充电
            nearest_station, charge_dist = find_nearest_charging_station(current_pos, charging_stations)
            if current_battery < charge_dist:
                uavs[
                    uav_idx].infeasible_reason = f"最后任务完成后电量不足以返回最近的充电站。当前电量:{current_battery:.2f}km, 需要:{charge_dist:.2f}km"
                return False

    return True


def visualize_path(solution: List[List[Task]], uavs: List[UAV], all_tasks: List[Task], warehouse: Tuple[float, float],
                   charging_stations: List[Tuple[float, float]]):
    colors = ["#FF0000", "#00FF00", "#0000FF", "#FF00FF", "#00FFFF", "#FFA500"]
    gmap = gmplot.GoogleMapPlotter(warehouse[1], warehouse[0], 12)

    # 标记仓库
    gmap.marker(warehouse[1], warehouse[0], color='black', title='Warehouse')

    # 标记充电站
    for i, station in enumerate(charging_stations, 1):
        gmap.marker(station[1], station[0], color='yellow', title=f'Charging Station {i}')

    # 绘制所有任务点
    for task in all_tasks:
        gmap.marker(task.sender[1], task.sender[0], color='blue', title=f"From {task.task_id}")
        gmap.marker(task.receiver[1], task.receiver[0], color='red', title=f"To {task.task_id}")

    # 绘制无人机路径
    for uav_idx, uav_tasks in enumerate(solution):
        if not uav_tasks:
            continue

        color = colors[uav_idx % len(colors)]
        path = [warehouse]

        # 主路径
        for task in uav_tasks:
            path.append(task.sender)
            path.append(task.receiver)

        # 充电路径（黄色虚线）
        for charge_path in uavs[uav_idx].charge_paths:
            gmap.plot(
                [charge_path['from'][1], charge_path['to_station'][1], charge_path['to_task'][1]],
                [charge_path['from'][0], charge_path['to_station'][0], charge_path['to_task'][0]],
                "#FFFF00", edge_width=2, linestyle="--", alpha=0.7
            )

        # 绘制路径
        lats = [p[1] for p in path]
        lngs = [p[0] for p in path]
        gmap.plot(lats, lngs, color=color, edge_width=2.5, title=f"UAV {uav_idx}")

    gmap.draw("optimized_paths.html")
    webbrowser.open("optimized_paths.html")


def calculate_charging_stations(tasks: List[Task], n_stations: int = 4) -> List[Tuple[float, float]]:
    """使用改进的K-means算法计算充电站位置"""
    # 设置随机种子以确保结果稳定
    random.seed(10)
    np.random.seed(10)

    # 收集所有任务点
    all_points = []
    for task in tasks:
        all_points.append([task.sender[0], task.sender[1]])
        all_points.append([task.receiver[0], task.receiver[1]])

    # 转换为numpy数组并进行标准化
    X = np.array(all_points)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 使用多次K-means并选择最佳结果
    best_inertia = float('inf')
    best_centers = None
    for _ in range(10):  # 尝试10次
        kmeans = KMeans(n_clusters=n_stations, random_state=10)
        kmeans.fit(X_scaled)
        if kmeans.inertia_ < best_inertia:
            best_inertia = kmeans.inertia_
            best_centers = kmeans.cluster_centers_

    # 转换回原始坐标
    charging_stations = []
    for center in best_centers:
        center_original = scaler.inverse_transform(center.reshape(1, -1))[0]
        charging_stations.append((float(center_original[0]), float(center_original[1])))

    return charging_stations


def find_nearest_charging_station(pos: Tuple[float, float], charging_stations: List[Tuple[float, float]]) -> Tuple[
    Tuple[float, float], float]:
    """找到最近的充电站"""
    if not charging_stations:
        raise ValueError("没有可用的充电站")

    min_dist = float('inf')
    nearest_station = charging_stations[0]  # 默认使用第一个充电站

    for station in charging_stations:
        dist = distance(pos, station)
        if dist < min_dist:
            min_dist = dist
            nearest_station = station

    return nearest_station, min_dist


if __name__ == "__main__":
    # 设置随机种子以确保结果稳定
    random.seed(10)
    np.random.seed(10)

    input_file = r'F:\PythonProject1\delivery_700_small_area.csv'  # 使用相对路径
    num_uavs = 8  # 无人机数量

    try:
        tasks = read_tasks_from_csv(input_file)
        print(f"成功读取数据文件 {input_file}，共 {len(tasks)} 个任务")
    except Exception as e:
        print(f"读取文件错误: {e}")
        print("请确保数据文件在正确的位置")
        exit(1)

    warehouse = calculate_warehouse(tasks)
    print(f"仓库位置：({warehouse[0]:.6f}, {warehouse[1]:.6f})")

    # 计算充电站位置
    charging_stations = calculate_charging_stations(tasks, n_stations=6)
    print("\n充电站位置：")
    for i, station in enumerate(charging_stations, 1):
        print(f"充电站 {i}: ({station[0]:.6f}, {station[1]:.6f})")

    print(f"\n使用参数: {num_uavs}架无人机")

    start_time = time.time()
    uavs = [UAV(i) for i in range(num_uavs)]  # 使用默认速度75

    # 初始化无人机状态
    uav_states = [{
        'current_pos': warehouse,
        'current_time': datetime(2023, 10, 1, 0, 0, 0).timestamp(),
        'current_battery': uavs[i].max_battery,
        'task_sequence': [],
        'needs_charging': False
    } for i in range(num_uavs)]

    initial_solution = generate_initial_solution(tasks, num_uavs, warehouse, uavs, uav_states, charging_stations)
    end_time = time.time()

    print("\n各无人机任务分配情况：")
    total_dist = 0.0  # 用于累计所有无人机的飞行距离

    # 设置初始时间为2023年10月1日0点
    initial_time = datetime(2023, 10, 1, 0, 0, 0).timestamp()

    # 收集所有已分配和已完成的任务
    all_assigned_tasks = []
    completed_tasks = []
    reasons_by_uav = {}  # 记录每个无人机路径不可行的原因

    # 任务执行详情字典
    task_execution_details = {}
    for task in tasks:
        task_execution_details[task.task_id] = {
            'assigned_to': None,
            'order_time': task.otime.strftime("%Y/%m/%d %H:%M:%S"),
            'deadline': task.dronetime.strftime("%Y/%m/%d %H:%M:%S"),
            'arrival_time': None,
            'completion_time': None,
            'is_completed': False
        }

    for uav_idx, uav_tasks in enumerate(initial_solution):
        # 收集所有分配的任务
        for task in uav_tasks:
            all_assigned_tasks.append(task.task_id)
            task_execution_details[task.task_id]['assigned_to'] = uav_idx

        dist = calculate_single_uav_distance(uav_tasks, warehouse, charging_stations, uavs[uav_idx])
        # 处理可能的无穷大值
        if dist != float('inf'):
            print(f"\n无人机 {uav_idx}:")
            print(f"  任务数: {len(uav_tasks)}")
            print(f"  充电次数: {len(uavs[uav_idx].actual_charge_log)}")
            print(f"  飞行距离: {dist:.2f}km")

            # 累加到总飞行距离
            total_dist += dist

            # 详细输出任务执行情况
            if uav_tasks:
                print(f"  任务序列: {[task.task_id for task in sorted(uav_tasks, key=lambda t: t.dronetime_ts)]}")
                print(f"  详细任务执行过程:")

                # 模拟执行任务过程，记录详细信息
                current_pos = warehouse
                current_time = initial_time
                current_battery = uavs[uav_idx].max_battery
                current_uav = uavs[uav_idx]

                for i, task in enumerate(sorted(uav_tasks, key=lambda t: t.dronetime_ts)):
                    # 计算任务所需总距离
                    task_dist = distance(current_pos, task.sender) + distance(task.sender, task.receiver)
                    to_sender_dist = distance(current_pos, task.sender)

                    # 检查电量是否足够
                    if current_battery < task_dist + 0.2 * current_uav.max_battery:
                        # 找到最近的充电站
                        nearest_station, return_dist = find_nearest_charging_station(current_pos, charging_stations)
                        print(
                            f"    - 电量不足，前往最近的充电站: 距离{return_dist:.2f}km, 剩余电量{current_battery:.2f}km")
                        current_time += (return_dist / current_uav.speed) * 3600
                        current_battery -= return_dist

                        charge_amount = current_uav.max_battery - current_battery
                        charge_time = charge_amount * current_uav.charge_time_per_km
                        print(f"    - 在充电站充电: 充电{charge_amount:.2f}km, 耗时{charge_time / 3600:.2f}小时")

                        current_time += charge_time
                        current_battery = current_uav.max_battery
                        current_pos = nearest_station

                    # 等待到下单时间
                    if current_time < task.otime.timestamp():
                        waiting_time = task.otime.timestamp() - current_time
                        print(f"    - 等待任务{task.task_id}下单: {waiting_time / 3600:.2f}小时")
                        current_time = task.otime.timestamp()

                    # 从当前位置飞往任务起点
                    to_sender_time = (to_sender_dist / current_uav.speed) * 3600
                    arrival_time = current_time + to_sender_time
                    print(
                        f"    - 飞往任务{task.task_id}起点: 距离{to_sender_dist:.2f}km, 耗时{to_sender_time / 3600:.2f}小时")

                    # 执行任务
                    task_time = (task_dist / current_uav.speed) * 3600
                    print(f"    - 执行任务{task.task_id}: 距离{task_dist:.2f}km, 耗时{task_time / 3600:.2f}小时")

                    current_time = arrival_time + task_time
                    current_battery -= task_dist
                    current_pos = task.receiver

                    # 记录到达和完成时间
                    arrival_datetime = datetime.fromtimestamp(arrival_time)
                    completion_time = datetime.fromtimestamp(current_time)
                    print(
                        f"    - 到达任务{task.task_id}起点: {arrival_datetime.strftime('%Y/%m/%d %H:%M:%S')}, 截止时间: {task.dronetime.strftime('%Y/%m/%d %H:%M:%S')}")
                    print(
                        f"    - 完成任务{task.task_id}: {completion_time.strftime('%Y/%m/%d %H:%M:%S')}, 剩余电量: {current_battery:.2f}km")

                    task_execution_details[task.task_id].update({
                        'arrival_time': arrival_datetime.strftime("%Y/%m/%d %H:%M:%S"),
                        'completion_time': completion_time.strftime("%Y/%m/%d %H:%M:%S"),
                        'is_completed': True
                    })
                    completed_tasks.append(task.task_id)

                # 返回仓库
                return_dist = distance(current_pos, warehouse)
                if current_battery < return_dist:
                    # 如果电量不足，需要先充电
                    nearest_station, charge_dist = find_nearest_charging_station(current_pos, charging_stations)
                    print(f"    - 电量不足，前往最近的充电站: 距离{charge_dist:.2f}km, 剩余电量{current_battery:.2f}km")
                    current_time += (charge_dist / current_uav.speed) * 3600
                    current_battery -= charge_dist

                    charge_amount = current_uav.max_battery - current_battery
                    charge_time = charge_amount * current_uav.charge_time_per_km
                    print(f"    - 在充电站充电: 充电{charge_amount:.2f}km, 耗时{charge_time / 3600:.2f}小时")

                    current_time += charge_time
                    current_battery = current_uav.max_battery
                    current_pos = nearest_station

                    # 从充电站返回仓库
                    return_time = (distance(nearest_station, warehouse) / current_uav.speed) * 3600
                    print(
                        f"    - 从充电站返回仓库: 距离{distance(nearest_station, warehouse):.2f}km, 耗时{return_time / 3600:.2f}小时")
                else:
                    return_time = (return_dist / current_uav.speed) * 3600
                    print(f"    - 返回仓库: 距离{return_dist:.2f}km, 耗时{return_time / 3600:.2f}小时")
        else:
            print(f"\n无人机 {uav_idx}: 任务数 {len(uav_tasks)} - 路径不可行")
            print(f"  不可行原因: {uavs[uav_idx].infeasible_reason}")
            reasons_by_uav[uav_idx] = uavs[uav_idx].infeasible_reason

    # 计算未完成的任务
    incomplete_tasks = set(all_assigned_tasks) - set(completed_tasks)

    # 计算未分配的任务
    all_task_ids = [task.task_id for task in tasks]
    unassigned_tasks = set(all_task_ids) - set(all_assigned_tasks)

    print(f"\n总飞行距离：{total_dist:.2f}km")
    print(f"计算耗时：{end_time - start_time:.2f}秒")

    # 打印任务完成情况统计
    print(f"\n任务完成情况统计：")
    print(f"总任务数: {len(tasks)}")
    print(f"已分配任务数: {len(all_assigned_tasks)}")
    print(f"已完成任务数: {len(completed_tasks)}")

    # 任务执行时间分析
    if completed_tasks:
        total_waiting_time = 0
        total_execution_time = 0
        earliest_task = None
        latest_task = None
        earliest_time = float('inf')
        latest_time = 0

        for task_id in completed_tasks:
            details = task_execution_details[task_id]
            if details['arrival_time'] and details['completion_time']:
                order_time = datetime.strptime(details['order_time'], "%Y/%m/%d %H:%M:%S")
                arrival_time = datetime.strptime(details['arrival_time'], "%Y/%m/%d %H:%M:%S")
                completion_time = datetime.strptime(details['completion_time'], "%Y/%m/%d %H:%M:%S")

                waiting_seconds = (arrival_time - order_time).total_seconds()
                execution_seconds = (completion_time - arrival_time).total_seconds()

                total_waiting_time += waiting_seconds
                total_execution_time += execution_seconds

                task_start_timestamp = arrival_time.timestamp()
                task_end_timestamp = completion_time.timestamp()

                if task_start_timestamp < earliest_time:
                    earliest_time = task_start_timestamp
                    earliest_task = task_id

                if task_end_timestamp > latest_time:
                    latest_time = task_end_timestamp
                    latest_task = task_id

        avg_waiting_time = total_waiting_time / len(completed_tasks) / 3600
        avg_execution_time = total_execution_time / len(completed_tasks) / 3600
        print(f"\n任务时间统计:")
        print(f"平均等待时间: {avg_waiting_time:.2f}小时")
        print(f"平均执行时间: {avg_execution_time:.2f}小时")
        print(
            f"最早开始任务: 任务{earliest_task} 于 {datetime.fromtimestamp(earliest_time).strftime('%Y/%m/%d %H:%M:%S')}")
        print(f"最晚完成任务: 任务{latest_task} 于 {datetime.fromtimestamp(latest_time).strftime('%Y/%m/%d %H:%M:%S')}")

    if incomplete_tasks:
        print(f"\n未完成任务数: {len(incomplete_tasks)}")
        if len(incomplete_tasks) <= 20:
            print(f"未完成任务ID: {sorted(list(incomplete_tasks))}")
        else:
            print(f"未完成任务ID (部分): {sorted(list(incomplete_tasks))[:20]}...")

        print(f"\n不可行路径原因分析:")
        for uav_idx in reasons_by_uav:
            print(f"无人机 {uav_idx}: {reasons_by_uav[uav_idx]}")

    if unassigned_tasks:
        print(f"\n未分配任务数: {len(unassigned_tasks)}")
        if len(unassigned_tasks) <= 20:
            print(f"未分配任务ID: {sorted(list(unassigned_tasks))}")
        else:
            print(f"未分配任务ID (部分): {sorted(list(unassigned_tasks))[:20]}...")

    if len(completed_tasks) > 0:
        visualize_path(initial_solution, uavs, tasks, warehouse, charging_stations)
    else:
        print("\n没有可行路径，跳过路径可视化。")

