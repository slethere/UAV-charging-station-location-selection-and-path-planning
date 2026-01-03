import math
import numpy as np
import csv
import gmplot
import webbrowser
import time
import random
from datetime import datetime
from typing import List, Tuple, Dict
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import SpectralClustering
import networkx as nx
import community as community_louvain  # 添加 python-louvain 库的导入
import multiprocessing as mp
import os

# 设置全局随机种子
SEED = 14
random.seed(SEED)
np.random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)

# 如果使用了TensorFlow或PyTorch,也需要设置它们的随机种子
try:
    import tensorflow as tf

    tf.random.set_seed(SEED)
except ImportError:
    pass

try:
    import torch

    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
except ImportError:
    pass


class UAV:
    def __init__(self, uid, speed=75):
        self.id = uid
        self.base_speed = speed  # 基础速度（无负载时）
        self.current_speed = speed  # 当前速度（考虑负载后）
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
        self.current_load = 0  # 当前负载（订单数）
        self.load_speed_penalty = 0.02  # 每单位负载减少的速度（每个订单降低2%）
        self.load_energy_penalty = 0.05  # 每单位负载增加的电量消耗（每个订单增加5%）

        # 新增起飞和降落相关参数
        self.flight_height = 0.1  # 飞行高度（千米，100米）
        self.takeoff_speed = 29  # 起飞速度（km/h）
        self.landing_speed = 21.5  # 降落速度（km/h）

    def update_load(self, order_cnt):
        """更新负载并调整速度和耗电系数"""
        self.current_load = order_cnt
        # 速度随负载增加而降低，每个订单降低2%，最多降低50%
        speed_reduction = min(0.5, order_cnt * self.load_speed_penalty)
        self.current_speed = self.base_speed * (1 - speed_reduction)

    def get_battery_consumption_rate(self):
        """获取当前负载下的电池消耗系数"""
        # 每个订单增加5%的电池消耗，最多增加100%
        consumption_increase = min(1.0, self.current_load * self.load_energy_penalty)
        return 1 + consumption_increase

    def calculate_vertical_time(self, is_takeoff=True):
        """计算垂直起飞或降落所需时间（小时）"""
        speed = self.takeoff_speed if is_takeoff else self.landing_speed
        return self.flight_height / speed

    def get_total_vertical_time(self):
        """获取一次起飞加降落的总时间（小时）"""
        return self.calculate_vertical_time(True) + self.calculate_vertical_time(False)

    def get_vertical_distance(self):
        """获取一次起飞加降落的总垂直距离（千米）"""
        return self.flight_height * 2


class Task:
    def __init__(self, task_id, sender_X, sender_Y, receiver_X, receiver_Y, otime, dronetime, order_cnt=1):
        self.task_id = int(task_id)
        self.sender = (float(sender_X), float(sender_Y))
        self.receiver = (float(receiver_X), float(receiver_Y))
        self.otime = datetime.strptime(otime.strip(), "%Y/%m/%d %H:%M")
        self.dronetime = datetime.strptime(dronetime.strip(), "%Y/%m/%d %H:%M")
        self.dronetime_ts = self.dronetime.timestamp()
        self.order_cnt = int(order_cnt)  # 订单数量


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
                order_cnt=int(row.get('order_cnt', 1))  # 使用get方法并提供默认值1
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

    # 如果有任务，加入第一次从仓库起飞的垂直距离
    if uav_tasks:
        total_dist += uav.get_vertical_distance()
        current_time += uav.get_total_vertical_time() * 3600  # 转换为秒
        uav.current_battery -= uav.get_vertical_distance() * uav.get_battery_consumption_rate()

    # 按配送开始时间排序
    sorted_tasks = sorted(uav_tasks, key=lambda t: t.dronetime_ts)

    for i, task in enumerate(sorted_tasks):
        # 更新UAV负载
        uav.update_load(task.order_cnt)

        # 计算到任务起点的距离
        to_sender_dist = distance(current_pos, task.sender)
        # 计算任务执行距离
        task_execution_dist = distance(task.sender, task.receiver)
        # 计算总任务距离（包括垂直起降距离）
        total_task_dist = to_sender_dist + task_execution_dist + uav.get_vertical_distance() * 2

        # 考虑负载影响的电池消耗
        battery_consumption = total_task_dist * uav.get_battery_consumption_rate()

        # 检查电量是否足够
        if uav.current_battery < battery_consumption + 0.2 * uav.max_battery:
            # 找到最近的充电站
            nearest_station, return_dist = find_nearest_charging_station(current_pos, charging_stations)
            if uav.current_battery < return_dist * uav.get_battery_consumption_rate():
                uav.infeasible_reason = f"执行任务{task.task_id}时电量不足以返回最近的充电站。当前电量:{uav.current_battery:.2f}km, 需要:{return_dist:.2f}km"
                return float('inf')  # 无法返回，路径无效

            # 执行充电操作
            total_dist += return_dist + uav.get_vertical_distance() * 2  # 加入充电站起降距离
            current_time += (return_dist / uav.current_speed) * 3600 + uav.get_total_vertical_time() * 3600  # 加入充电站起降时间
            uav.current_battery -= (return_dist + uav.get_vertical_distance() * 2) * uav.get_battery_consumption_rate()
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
            current_time += (return_dist / uav.current_speed) * 3600 + charge_time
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

        # 执行任务（包括起飞和降落）
        task_time = (task_execution_dist / uav.current_speed) * 3600 + uav.get_total_vertical_time() * 3600
        total_dist += task_execution_dist + uav.get_vertical_distance() * 2  # 添加任务执行距离和垂直距离
        uav.current_battery -= total_task_dist * uav.get_battery_consumption_rate()
        current_time += task_time
        current_pos = task.receiver

        # 更新无人机最后时间
        uav.last_end_time = current_time

        # 记录已完成的任务
        uav.route.append(task.task_id)

    # 最后返回仓库
    return_dist = distance(current_pos, warehouse)
    if uav.current_battery < return_dist * uav.get_battery_consumption_rate():
        # 如果电量不足，需要先充电
        nearest_station, charge_dist = find_nearest_charging_station(current_pos, charging_stations)
        if uav.current_battery < charge_dist * uav.get_battery_consumption_rate():
            uav.infeasible_reason = f"最后任务完成后电量不足以返回最近的充电站。当前电量:{uav.current_battery:.2f}km, 需要:{charge_dist:.2f}km"
            return float('inf')

        # 记录充电日志
        charge_amount = uav.max_battery - (uav.current_battery - charge_dist * uav.get_battery_consumption_rate())
        charge_time = charge_amount * uav.charge_time_per_km
        uav.actual_charge_log.append((
            datetime.fromtimestamp(current_time).strftime("%Y/%m/%d %H:%M:%S"),
            f"在充电站充电 {charge_amount:.1f}km"
        ))

        # 更新状态
        total_dist += charge_dist + distance(nearest_station, warehouse) + uav.get_vertical_distance() * 2
        current_time += (charge_dist / uav.current_speed) * 3600 + charge_time + uav.get_total_vertical_time() * 3600
        current_pos = warehouse
    else:
        total_dist += return_dist + uav.get_vertical_distance()  # 加入降落距离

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
        task_time = (task_dist / uavs[i].current_speed) * 3600  # 计算任务执行时间

        # 等待到下单时间
        if uav_states[i]['current_time'] < task.otime.timestamp():
            uav_states[i]['current_time'] = task.otime.timestamp()

        # 从当前位置飞往任务起点
        to_sender_dist = distance(warehouse, task.sender)
        to_sender_time = (to_sender_dist / uavs[i].current_speed) * 3600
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
                total_time = current_time + (return_dist / uavs[uav_idx].current_speed) * 3600 + charge_time + (
                        distance(nearest_station, task.sender) / uavs[uav_idx].current_speed) * 3600
            else:
                # 电量足够，直接计算总时间
                total_time = current_time + (to_sender_dist / uavs[uav_idx].current_speed) * 3600

            # 确保不早于下单时间
            if total_time < task.otime.timestamp():
                total_time = task.otime.timestamp() + (to_sender_dist / uavs[uav_idx].current_speed) * 3600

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
            task_time = (task_dist / uavs[best_uav_idx].current_speed) * 3600

            # 第二次验证：执行充电操作
            if current_battery < task_dist + 0.2 * uavs[best_uav_idx].max_battery:
                nearest_station, return_dist = find_nearest_charging_station(current_pos, charging_stations)
                charge_amount = uavs[best_uav_idx].max_battery - (current_battery - return_dist)
                charge_time = charge_amount * 60

                # 更新状态（充电）
                uav_states[best_uav_idx].update({
                    'current_pos': nearest_station,
                    'current_time': current_time + (
                            return_dist / uavs[best_uav_idx].current_speed) * 3600 + charge_time,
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
            to_sender_time = (to_sender_dist / uavs[best_uav_idx].current_speed) * 3600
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
                total_time = current_time + (return_dist / uavs[uav_idx].current_speed) * 3600 + charge_time + (
                        distance(nearest_station, task.sender) / uavs[uav_idx].current_speed) * 3600
            else:
                # 电量足够，直接计算总时间
                total_time = current_time + (to_sender_dist / uavs[uav_idx].current_speed) * 3600

            # 确保不早于下单时间
            if total_time < task.otime.timestamp():
                total_time = task.otime.timestamp() + (to_sender_dist / uavs[uav_idx].current_speed) * 3600

            # 检查是否能在截止时间前到达
            if total_time > task.dronetime_ts:
                arrive_time = datetime.fromtimestamp(total_time).strftime("%Y/%m/%d %H:%M:%S")
                deadline_time = datetime.fromtimestamp(task.dronetime_ts).strftime("%Y/%m/%d %H:%M:%S")
                uavs[
                    uav_idx].infeasible_reason = f"任务{task.task_id}到达时间({arrive_time})超过了截止时间({deadline_time})"
                return False

            # 执行任务
            task_time = (task_dist / uavs[uav_idx].current_speed) * 3600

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
    highlight_color = "#FFA500"  # 橙色，突出显示
    normal_color = "#000000"     # 黑色
    gmap = gmplot.GoogleMapPlotter(warehouse[1], warehouse[0], 12)

    # 创建任务到无人机的映射
    task_to_uav = {}
    for uav_idx, uav_tasks in enumerate(solution):
        for task in uav_tasks:
            task_to_uav[task.task_id] = uav_idx

    # 先绘制普通无人机的任务点
    for task in all_tasks:
        if task.task_id in task_to_uav and task_to_uav[task.task_id] != 0:
            alpha = 0.9
            gmap.circle(task.sender[1], task.sender[0], radius=50, color='blue', edge_width=1, face_alpha=alpha, title=f"From {task.task_id}")
            gmap.circle(task.receiver[1], task.receiver[0], radius=50, color='red', edge_width=1, face_alpha=alpha, title=f"To {task.task_id}")
        elif task.task_id not in task_to_uav:
            gmap.circle(task.sender[1], task.sender[0], radius=50, color='gray', edge_width=1, face_alpha=0.3, title=f"From {task.task_id}")
            gmap.circle(task.receiver[1], task.receiver[0], radius=50, color='gray', edge_width=1, face_alpha=0.3, title=f"To {task.task_id}")
    # 再绘制高亮无人机的任务点
    for task in all_tasks:
        if task.task_id in task_to_uav and task_to_uav[task.task_id] == 0:
            alpha = 0.9
            gmap.circle(task.sender[1], task.sender[0], radius=50, color='blue', edge_width=1, face_alpha=alpha, title=f"From {task.task_id}")
            gmap.circle(task.receiver[1], task.receiver[0], radius=50, color='red', edge_width=1, face_alpha=alpha, title=f"To {task.task_id}")

    # 绘制充电站
    for i, station in enumerate(charging_stations, 1):
        gmap.marker(station[1], station[0], color='yellow', title=f'Charging Station {i}')
        try:
            gmap.text(station[1], station[0], str(i), color='black', font_size=24)
        except:
            pass

    # 绘制仓库
    gmap.marker(warehouse[1], warehouse[0], color='green', title='Warehouse')

    # 先绘制普通无人机路径
    for uav_idx, uav_tasks in enumerate(solution):
        if uav_idx == 0 or not uav_tasks:
            continue
        color = normal_color
        edge_width = 1.5
        path_alpha = 0.3
        path = [warehouse]
        for task in uav_tasks:
            path.append(task.sender)
            path.append(task.receiver)
        lats = [p[1] for p in path]
        lngs = [p[0] for p in path]
        gmap.plot(lats, lngs, color=color, edge_width=edge_width, alpha=path_alpha, title=f"UAV {uav_idx}")
        for charge_path in uavs[uav_idx].charge_paths:
            gmap.plot(
                [charge_path['from'][1], charge_path['to_station'][1]],
                [charge_path['from'][0], charge_path['to_station'][0]],
                color, edge_width=edge_width, linestyle="--", alpha=path_alpha
            )
            gmap.plot(
                [charge_path['to_station'][1], charge_path['to_task'][1]],
                [charge_path['to_station'][0], charge_path['to_task'][0]],
                color, edge_width=edge_width, linestyle="--", alpha=path_alpha
            )
    # 最后绘制高亮无人机路径
    uav_idx = 0
    uav_tasks = solution[0]
    if uav_tasks:
        color = highlight_color
        edge_width = 2.5
        path_alpha = 0.9
        path = [warehouse]
        for task in uav_tasks:
            path.append(task.sender)
            path.append(task.receiver)
        lats = [p[1] for p in path]
        lngs = [p[0] for p in path]
        gmap.plot(lats, lngs, color=color, edge_width=edge_width, alpha=path_alpha, title=f"UAV {uav_idx}")
        for charge_path in uavs[uav_idx].charge_paths:
            gmap.plot(
                [charge_path['from'][1], charge_path['to_station'][1]],
                [charge_path['from'][0], charge_path['to_station'][0]],
                color, edge_width=edge_width, linestyle="--", alpha=path_alpha
            )
            gmap.plot(
                [charge_path['to_station'][1], charge_path['to_task'][1]],
                [charge_path['to_station'][0], charge_path['to_task'][0]],
                color, edge_width=edge_width, linestyle="--", alpha=path_alpha
            )

    gmap.draw("optimized_paths.html")
    # 自动将地图API脚本链接加上hl=en和language=en参数，使底图为英文
    html_file = "optimized_paths.html"
    try:
        with open(html_file, 'r', encoding='utf-8') as f:
            html_content = f.read()
        # 替换Google Maps API脚本链接，添加hl=en和language=en参数
        html_content = html_content.replace(
            "maps.googleapis.com/maps/api/js?",
            "maps.googleapis.com/maps/api/js?hl=en&language=en&"
        )
        with open(html_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
    except Exception as e:
        print(f"[Warning] Failed to set map language to English: {e}")
    webbrowser.open("optimized_paths.html")


def calculate_charging_stations(tasks: List[Task], n_stations: int = 6) -> List[Tuple[float, float]]:
    """使用改进的Louvain社区检测算法计算充电站位置，兼顾任务完成和距离优化"""
    # 设置随机种子以确保结果稳定
    random.seed(10)
    np.random.seed(10)

    # 获取仓库位置
    warehouse = calculate_warehouse(tasks)

    # 收集所有任务点
    all_points = []
    point_to_index = {}  # 坐标到索引的映射
    point_time_windows = {}  # 记录每个点的时间窗口
    point_distances = {}  # 记录每个点到其他点的距离特征
    point_scores = {}  # 记录每个点的综合得分
    index_counter = 0

    for task in tasks:
        # 计算任务时间窗口（小时）
        time_window = (task.dronetime - task.otime).total_seconds() / 3600

        # 添加发送点
        if task.sender not in point_to_index:
            point_to_index[task.sender] = index_counter
            all_points.append(task.sender)
            point_time_windows[task.sender] = time_window
            index_counter += 1

        # 添加接收点
        if task.receiver not in point_to_index:
            point_to_index[task.receiver] = index_counter
            all_points.append(task.receiver)
            point_time_windows[task.receiver] = time_window
            index_counter += 1

    # 预计算每个点的距离特征
    for point in all_points:
        # 计算到其他点的距离
        distances = [distance(point, p) for p in all_points]
        # 计算到仓库的距离
        warehouse_dist = distance(point, warehouse)

        point_distances[point] = {
            'avg_dist': sum(distances) / len(distances),
            'min_dist': min(distances),
            'max_dist': max(distances),
            'median_dist': sorted(distances)[len(distances) // 2],
            'warehouse_dist': warehouse_dist
        }

        # 计算距离特征得分
        dist_features = point_distances[point]
        # 调整距离特征得分计算，增加到仓库距离的考虑
        point_scores[point] = (
                1.0 / (dist_features['avg_dist'] + 0.1) * 0.3 +
                1.0 / (dist_features['min_dist'] + 0.1) * 0.2 +
                1.0 / (dist_features['median_dist'] + 0.1) * 0.2 +
                1.0 / (dist_features['warehouse_dist'] + 10.0) * 0.3  # 考虑到仓库的距离
        )

    # 创建图形对象
    G = nx.Graph()

    # 添加节点，增加节点属性
    for idx, point in enumerate(all_points):
        # 计算时间窗口紧迫度（时间窗口越短越紧迫）
        urgency = 1.0 / (point_time_windows[point] + 0.1)
        G.add_node(idx, pos=point, urgency=urgency, dist_score=point_scores[point])

    # 添加边：连接距离较近的点，优化权重计算
    # 增加最大连接距离，确保更好的覆盖
    max_dist = 11.0
    for i in range(len(all_points)):
        for j in range(i + 1, len(all_points)):
            dist = distance(all_points[i], all_points[j])
            # 只在距离较近的点之间添加边
            if dist < max_dist:
                # 获取节点属性
                urgency_i = G.nodes[i]['urgency']
                urgency_j = G.nodes[j]['urgency']
                dist_score_i = G.nodes[i]['dist_score']
                dist_score_j = G.nodes[j]['dist_score']

                # 优化权重计算，考虑距离、时间紧迫度和距离特征
                weight = (
                        (1.0 / (dist + 0.1)) *  # 距离因素
                        (1 + (urgency_i + urgency_j) / 2) *  # 时间紧迫度因素
                        (1 + (dist_score_i + dist_score_j) / 2)  # 距离特征因素
                )
                G.add_edge(i, j, weight=weight)

    # 使用Louvain算法检测社区
    # 调低分辨率参数，减少社区数量，确保更好覆盖
    communities = community_louvain.best_partition(G, resolution=0.8, random_state=42)

    # 为每个社区计算中心点位置
    community_centers = {}
    community_sizes = {}
    for node, community_id in communities.items():
        if community_id not in community_centers:
            community_centers[community_id] = []
            community_sizes[community_id] = 0
        community_centers[community_id].append(all_points[node])
        community_sizes[community_id] += 1

    # 计算每个社区的中心点
    community_scores = []

    for community_id, points in community_centers.items():
        if points:
            # 计算社区内点的平均距离
            if len(points) > 1:
                avg_community_dist = sum(distance(p1, p2) for p1 in points for p2 in points) / (
                        len(points) * (len(points) - 1))
            else:
                avg_community_dist = 0.1

            # 计算加权中心点
            weights = []
            for point in points:
                # 获取时间紧迫度
                urgency = point_time_windows[point]
                # 计算综合得分
                score = (
                        (1.0 / (urgency + 0.1)) * 0.3 +  # 时间紧迫度
                        point_scores[point] * 0.7  # 距离得分
                )
                weights.append(score)

            total_weight = sum(weights)
            if total_weight > 0:
                center_x = sum(p[0] * w for p, w in zip(points, weights)) / total_weight
                center_y = sum(p[1] * w for p, w in zip(points, weights)) / total_weight
            else:
                # 如果权重和为0，使用简单平均
                center_x = sum(p[0] for p in points) / len(points)
                center_y = sum(p[1] for p in points) / len(points)

            # 计算社区得分（考虑社区大小、紧凑度和时间紧迫度）
            avg_urgency = sum(1.0 / (point_time_windows[p] + 0.1) for p in points) / len(points)
            avg_dist_score = sum(point_scores[p] for p in points) / len(points)

            # 调整社区得分计算，增加社区规模的影响
            score = community_sizes[community_id] * (1.0 / (avg_community_dist + 0.1)) * avg_urgency * avg_dist_score
            community_scores.append((community_id, score, (float(center_x), float(center_y))))

    # 按得分排序选择前n_stations个社区
    community_scores.sort(key=lambda x: x[1], reverse=True)

    # 先最多选择n_stations-1个社区
    max_communities = min(n_stations - 1, len(community_scores))
    selected_communities = community_scores[:max_communities]
    charging_stations = [center for _, _, center in selected_communities]

    # 确保充电站列表包含仓库附近的位置
    warehouse_included = False
    warehouse_dist_threshold = 3.0  # 与仓库的距离阈值

    for station in charging_stations:
        if distance(station, warehouse) < warehouse_dist_threshold:
            warehouse_included = True
            break

    if not warehouse_included:
        # 找到离仓库最近但不太近的点
        potential_points = []
        for point in all_points:
            dist_to_warehouse = distance(point, warehouse)
            if 0.5 < dist_to_warehouse < warehouse_dist_threshold:
                # 确保该点与现有充电站不太近
                min_dist_to_station = min(
                    distance(point, station) for station in charging_stations) if charging_stations else float('inf')
                if min_dist_to_station > 2.0:
                    potential_points.append((point, dist_to_warehouse))

        if potential_points:
            # 选择距离仓库适中的点
            potential_points.sort(key=lambda x: x[1])
            warehouse_station = potential_points[0][0]
            charging_stations.append(warehouse_station)
        else:
            # 如果没有合适的点，创建一个距离仓库较近的新点
            angle = random.uniform(0, 2 * math.pi)
            distance_offset = random.uniform(1.0, 2.0)
            new_x = warehouse[0] + distance_offset * math.cos(angle)
            new_y = warehouse[1] + distance_offset * math.sin(angle)
            charging_stations.append((new_x, new_y))

    # 如果社区数量不足，使用改进的补充方法
    remaining_slots = n_stations - len(charging_stations)
    if remaining_slots > 0:
        # 计算未覆盖区域
        all_covered_points = set()
        coverage_radius = 7.0  # 覆盖半径

        for station in charging_stations:
            for point in all_points:
                if distance(station, point) < coverage_radius:
                    all_covered_points.add(point)

        uncovered_points = [p for p in all_points if p not in all_covered_points]

        # 如果有未覆盖的点，优先选择
        if uncovered_points:
            # 计算每个未覆盖点的得分
            uncovered_scores = []
            for point in uncovered_points:
                # 计算周围点的密度
                nearby_points = sum(1 for p in all_points if distance(point, p) < 5.0)
                # 计算到现有充电站的最小距离
                min_dist_to_station = min(distance(point, station) for station in charging_stations)
                # 计算得分
                score = nearby_points * (1 + 1.0 / (min_dist_to_station + 0.1))
                uncovered_scores.append((point, score))

            # 按得分排序
            uncovered_scores.sort(key=lambda x: x[1], reverse=True)

            # 选择最高得分的点
            for point, _ in uncovered_scores:
                if len(charging_stations) < n_stations:
                    # 确保与现有充电站距离适中
                    min_dist_to_station = min(distance(point, station) for station in charging_stations)
                    if min_dist_to_station > 2.0:
                        charging_stations.append(point)
                        if len(charging_stations) >= n_stations:
                            break

        # 如果仍然不足，使用综合评分方法
        if len(charging_stations) < n_stations:
            # 计算所有点的综合得分
            point_scores_list = []
            for point in all_points:
                # 计算到现有充电站的最小距离
                min_dist_to_station = min(distance(point, station) for station in charging_stations)
                # 计算周围点的密度
                nearby_points = sum(1 for p in all_points if distance(point, p) < 4.0)
                # 获取时间紧迫度
                urgency = 1.0 / (point_time_windows[point] + 0.1)
                # 计算得分
                score = (
                        nearby_points * 0.3 +
                        (min_dist_to_station) * 0.4 +  # 鼓励分散
                        urgency * 0.1 +
                        point_scores[point] * 0.2
                )
                point_scores_list.append((point, score))

            # 按得分排序
            point_scores_list.sort(key=lambda x: x[1], reverse=True)

            # 选择得分高的点作为补充充电站
            for point, _ in point_scores_list:
                # 确保与现有充电站不太近
                too_close = False
                for station in charging_stations:
                    if distance(point, station) < 2.0:
                        too_close = True
                        break

                if not too_close:
                    charging_stations.append(point)
                    if len(charging_stations) >= n_stations:
                        break

    # 确保充电站数量正确
    while len(charging_stations) > n_stations:
        charging_stations.pop()

    # 如果仍然不足，使用随机点补充
    while len(charging_stations) < n_stations:
        # 选择距离现有充电站较远的点
        max_min_dist = 0
        best_point = None

        for point in all_points:
            min_dist = min(distance(point, station) for station in charging_stations)
            if min_dist > max_min_dist:
                max_min_dist = min_dist
                best_point = point

        if best_point:
            charging_stations.append(best_point)
        else:
            # 如果找不到合适的点，使用随机点
            rand_point = random.choice(all_points)
            charging_stations.append(rand_point)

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


def process_task_batch(batch: List[Task], uav: UAV, warehouse: Tuple[float, float],
                       charging_stations: List[Tuple[float, float]]) -> Dict:
    """并行处理任务批次"""
    results = {
        'distance': 0.0,
        'feasible': True,
        'charge_log': [],
        'route': []
    }

    current_pos = warehouse
    current_battery = uav.max_battery
    current_time = 0.0

    for task in batch:
        # 计算任务所需距离
        to_sender_dist = distance(current_pos, task.sender)
        task_dist = to_sender_dist + distance(task.sender, task.receiver)

        # 检查电量
        if current_battery < task_dist + 0.2 * uav.max_battery:
            nearest_station, return_dist = find_nearest_charging_station(current_pos, charging_stations)
            if current_battery < return_dist:
                results['feasible'] = False
                return results

            # 充电操作
            results['distance'] += return_dist
            current_battery -= return_dist
            charge_amount = uav.max_battery - current_battery
            charge_time = charge_amount * uav.charge_time_per_km

            results['charge_log'].append((
                datetime.fromtimestamp(current_time).strftime("%Y/%m/%d %H:%M:%S"),
                f"充电 {charge_amount:.1f}km"
            ))

            current_battery = uav.max_battery
            results['distance'] += distance(nearest_station, task.sender)
            current_time += (return_dist / uav.current_speed) * 3600 + charge_time
            current_pos = nearest_station

        # 执行任务
        results['distance'] += task_dist
        current_battery -= task_dist
        current_time += (task_dist / uav.current_speed) * 3600
        current_pos = task.receiver
        results['route'].append(task.task_id)

    return results


def parallel_rrt_optimize(solution: List[List[Task]], warehouse: Tuple[float, float],
                          uavs: List[UAV], charging_stations: List[Tuple[float, float]],
                          max_iterations: int = 100) -> List[List[Task]]:
    """并行RRT优化"""
    # 使用全局种子
    local_random = random.Random(SEED)

    current_solution = solution
    current_distance = calculate_total_distance(current_solution, warehouse, uavs, charging_stations)
    best_solution = current_solution
    best_distance = current_distance
    no_improvement_count = 0
    max_no_improvement = 10

    # 使用进程池进行并行计算
    with mp.Pool(processes=mp.cpu_count()) as pool:
        for iteration in range(max_iterations):
            # 为每次迭代设置确定性种子
            local_random.seed(SEED + iteration)

            improved = False
            new_solutions = []

            # 对每个无人机的任务序列进行优化
            for uav_idx, uav_tasks in enumerate(current_solution):
                if not uav_tasks:
                    continue

                # 1. 使用RRT优化路径
                current_pos = warehouse
                current_battery = uavs[uav_idx].max_battery
                new_tasks = []

                for task in uav_tasks:
                    # 规划到任务起点的路径
                    path_to_sender = rrt_path_planning(
                        current_pos, task.sender,
                        charging_stations, current_battery,
                        uavs[uav_idx].max_battery
                    )

                    # 计算剩余电量
                    for i in range(len(path_to_sender) - 1):
                        current_battery -= distance(path_to_sender[i], path_to_sender[i + 1])
                        if path_to_sender[i + 1] in charging_stations:
                            current_battery = uavs[uav_idx].max_battery

                    # 规划任务执行路径
                    path_to_receiver = rrt_path_planning(
                        task.sender, task.receiver,
                        charging_stations, current_battery,
                        uavs[uav_idx].max_battery
                    )

                    # 更新状态
                    current_pos = task.receiver
                    for i in range(len(path_to_receiver) - 1):
                        current_battery -= distance(path_to_receiver[i], path_to_receiver[i + 1])
                        if path_to_receiver[i + 1] in charging_stations:
                            current_battery = uavs[uav_idx].max_battery

                    new_tasks.append(task)

                # 创建新解
                new_solution = [tasks[:] for tasks in current_solution]
                new_solution[uav_idx] = new_tasks
                new_solutions.append(new_solution)

                # 2. 基于时间窗口的任务重排序
                sorted_tasks = sorted(uav_tasks, key=lambda t: t.dronetime_ts)
                for i in range(len(sorted_tasks)):
                    for j in range(i + 1, len(sorted_tasks)):
                        temp_tasks = sorted_tasks.copy()
                        temp_tasks[i], temp_tasks[j] = temp_tasks[j], temp_tasks[i]

                        if is_feasible_sequence(temp_tasks, warehouse, uavs[uav_idx], charging_stations):
                            new_solution = [tasks[:] for tasks in current_solution]
                            new_solution[uav_idx] = temp_tasks
                            new_solutions.append(new_solution)

                # 3. 基于距离的任务重分配
                for other_uav_idx in range(len(current_solution)):
                    if other_uav_idx != uav_idx and current_solution[other_uav_idx]:
                        for task in uav_tasks:
                            new_solution = [tasks[:] for tasks in current_solution]
                            new_solution[uav_idx].remove(task)
                            new_solution[other_uav_idx].append(task)
                            new_solutions.append(new_solution)

            if new_solutions:
                # 并行评估候选解
                distances = pool.starmap(calculate_total_distance,
                                         [(s, warehouse, uavs, charging_stations) for s in new_solutions])

                # 选择最佳解
                min_dist_idx = np.argmin(distances)
                if distances[min_dist_idx] < current_distance:
                    current_solution = new_solutions[min_dist_idx]
                    current_distance = distances[min_dist_idx]
                    improved = True
                    if current_distance < best_distance:
                        best_solution = current_solution
                        best_distance = current_distance
                        no_improvement_count = 0
                        print(f"迭代 {iteration + 1}: 找到更好的解，距离: {best_distance:.2f}km")

            if not improved:
                no_improvement_count += 1
                if no_improvement_count >= max_no_improvement:
                    print(f"\n连续 {max_no_improvement} 次迭代无改进，停止优化")
                    break

    return best_solution


def save_solution(solution: List[List[Task]], distance: float, filename: str = "best_solution.txt"):
    """保存最优解到文件"""
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(f"总距离: {distance:.2f}km\n\n")
        for uav_idx, tasks in enumerate(solution):
            f.write(f"无人机 {uav_idx} 的任务序列:\n")
            task_ids = [task.task_id for task in tasks]
            f.write(f"{task_ids}\n\n")


# 添加RRT算法相关的类和函数
class RRTNode:
    def __init__(self, position: Tuple[float, float], parent=None):
        self.position = position
        self.parent = parent
        self.children = []
        self.cost = 0.0  # 从起点到当前节点的成本
        self.battery_level = 0.0  # 到达该节点时的电池电量


def distance_squared(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """计算两点间距离的平方"""
    return (p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2


def find_nearest_node(nodes: List[RRTNode], point: Tuple[float, float]) -> RRTNode:
    """找到距离目标点最近的节点"""
    return min(nodes, key=lambda n: distance_squared(n.position, point))


def steer(from_pos: Tuple[float, float], to_pos: Tuple[float, float], max_dist: float) -> Tuple[float, float]:
    """在两点之间按最大距离限制生成新点"""
    d = distance(from_pos, to_pos)
    if d <= max_dist:
        return to_pos

    # 计算单位向量
    dx = (to_pos[0] - from_pos[0]) / d
    dy = (to_pos[1] - from_pos[1]) / d

    # 返回新位置
    return (from_pos[0] + dx * max_dist, from_pos[1] + dy * max_dist)


def rrt_path_planning(start: Tuple[float, float], goal: Tuple[float, float],
                      charging_stations: List[Tuple[float, float]],
                      current_battery: float, max_battery: float,
                      max_iter: int = 1000, step_size: float = 2.0) -> List[Tuple[float, float]]:
    """
    使用RRT算法进行路径规划，考虑充电站和电池限制
    """
    # 使用全局种子
    local_random = random.Random(SEED)

    nodes = [RRTNode(start)]
    nodes[0].battery_level = current_battery
    goal_node = RRTNode(goal)

    # 将充电站添加为可能的中间点
    all_possible_points = charging_stations + [goal]

    for i in range(max_iter):
        # 使用i作为额外的种子来保证每次迭代的随机性一致
        local_random.seed(SEED + i)

        # 随机选择目标点
        if local_random.random() < 0.2:  # 20%概率直接选择目标或充电站
            target = local_random.choice(all_possible_points)
        else:
            # 在区域内随机采样
            min_x = min(start[0], goal[0]) - 0.1
            max_x = max(start[0], goal[0]) + 0.1
            min_y = min(start[1], goal[1]) - 0.1
            max_y = max(start[1], goal[1]) + 0.1
            target = (local_random.uniform(min_x, max_x), local_random.uniform(min_y, max_y))

        # 找到最近的节点
        nearest_node = find_nearest_node(nodes, target)

        # 在方向上前进一步
        new_pos = steer(nearest_node.position, target, step_size)

        # 检查是否可以到达新位置
        dist_to_new = distance(nearest_node.position, new_pos)
        new_battery_level = nearest_node.battery_level - dist_to_new

        # 如果是充电站，补充电量
        if new_pos in charging_stations:
            new_battery_level = max_battery

        # 如果电量足够，添加新节点
        if new_battery_level >= 0.2 * max_battery:  # 保持20%的安全余量
            new_node = RRTNode(new_pos, nearest_node)
            new_node.battery_level = new_battery_level
            new_node.cost = nearest_node.cost + dist_to_new
            nearest_node.children.append(new_node)
            nodes.append(new_node)

            # 检查是否可以连接到目标
            dist_to_goal = distance(new_pos, goal)
            if dist_to_goal <= step_size and new_battery_level >= dist_to_goal:
                goal_node.parent = new_node
                goal_node.cost = new_node.cost + dist_to_goal
                goal_node.battery_level = new_battery_level - dist_to_goal
                return extract_path(goal_node)

    # 如果没有找到路径，返回直接路径
    return [start, goal]


def extract_path(node: RRTNode) -> List[Tuple[float, float]]:
    """从目标节点回溯提取路径"""
    path = []
    current = node
    while current is not None:
        path.append(current.position)
        current = current.parent
    return path[::-1]


def is_feasible_sequence(tasks: List[Task], warehouse: Tuple[float, float],
                         uav: UAV, charging_stations: List[Tuple[float, float]]) -> bool:
    """检查任务序列是否可行"""
    current_pos = warehouse
    current_time = 0.0
    current_battery = uav.max_battery

    for task in tasks:
        to_sender_dist = distance(current_pos, task.sender)
        task_dist = to_sender_dist + distance(task.sender, task.receiver)

        if current_battery < task_dist + 0.2 * uav.max_battery:
            nearest_station, return_dist = find_nearest_charging_station(current_pos, charging_stations)
            if current_battery < return_dist:
                return False

            current_time += (return_dist / uav.current_speed) * 3600
            charge_amount = uav.max_battery - (current_battery - return_dist)
            charge_time = charge_amount * uav.charge_time_per_km
            current_time += charge_time
            current_battery = uav.max_battery
            current_pos = nearest_station

        current_time += (to_sender_dist / uav.current_speed) * 3600
        if current_time > task.dronetime_ts:
            return False

        current_battery -= task_dist
        current_pos = task.receiver

    return True


if __name__ == "__main__":
    input_file = r'F:\PythonProject1\delivery_700_small_area.csv'  # 使用相对路径
    num_uavs = 8  # 无人机数量
    num_processes = mp.cpu_count()  # 使用所有可用CPU核心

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

    print(f"\n使用参数: {num_uavs}架无人机, {num_processes}个并行进程")

    start_time = time.time()
    uavs = [UAV(i) for i in range(num_uavs)]  # 使用默认速度75

    # 初始化无人机状态
    uav_states = [{
        'current_pos': warehouse,
        'current_time': datetime(2023, 10, 1, 0, 0, 0).timestamp(),
        'current_battery': uavs[i].max_battery,
        'task_sequence': [],
        'needs_charging': False,
        'last_task_end_time': 0.0
    } for i in range(num_uavs)]

    # 生成初始解
    initial_solution = generate_initial_solution(tasks, num_uavs, warehouse, uavs, uav_states, charging_stations)
    initial_distance = calculate_total_distance(initial_solution, warehouse, uavs, charging_stations)
    print(f"\n初始解总距离: {initial_distance:.2f}km")

    # 运行RRT优化 (替换原来的VNS优化)
    print("\n开始RRT优化...")
    optimize_start_time = time.time()
    optimized_solution = parallel_rrt_optimize(
        initial_solution, warehouse, uavs, charging_stations
    )
    optimize_end_time = time.time()

    # 计算优化后的距离
    optimized_distance = calculate_total_distance(optimized_solution, warehouse, uavs, charging_stations)
    print(f"\nRRT优化后总距离: {optimized_distance:.2f}km")
    print(f"优化率: {((initial_distance - optimized_distance) / initial_distance * 100):.2f}%")
    print(f"优化耗时: {optimize_end_time - optimize_start_time:.2f}秒")

    # 保存最优解到文件
    save_solution(optimized_solution, optimized_distance)
    print(f"\n最优解已保存到 best_solution.txt")

    end_time = time.time()

    # 使用优化后的方案作为最终方案
    solution = optimized_solution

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

    for uav_idx, uav_tasks in enumerate(solution):
        # 收集所有分配的任务
        for task in uav_tasks:
            all_assigned_tasks.append(task.task_id)
            task_execution_details[task.task_id]['assigned_to'] = uav_idx

        dist = calculate_single_uav_distance(uav_tasks, warehouse, charging_stations, uavs[uav_idx])
        # 处理可能的无穷大值
        if dist != float('inf'):
            charging_count = len(uavs[uav_idx].actual_charge_log)
            print(f"\n无人机 {uav_idx}:")
            print(f"  任务数: {len(uav_tasks)}")
            print(f"  充电次数: {charging_count}次")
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
                        current_time += (return_dist / current_uav.current_speed) * 3600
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
                    to_sender_time = (to_sender_dist / current_uav.current_speed) * 3600
                    arrival_time = current_time + to_sender_time
                    print(
                        f"    - 飞往任务{task.task_id}起点: 距离{to_sender_dist:.2f}km, 耗时{to_sender_time / 3600:.2f}小时")

                    # 执行任务
                    task_time = (task_dist / current_uav.current_speed) * 3600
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
                    current_time += (charge_dist / current_uav.current_speed) * 3600
                    current_battery -= charge_dist

                    charge_amount = current_uav.max_battery - current_battery
                    charge_time = charge_amount * current_uav.charge_time_per_km
                    print(f"    - 在充电站充电: 充电{charge_amount:.2f}km, 耗时{charge_time / 3600:.2f}小时")

                    current_time += charge_time
                    current_battery = current_uav.max_battery
                    current_pos = nearest_station

                    # 从充电站返回仓库
                    return_time = (distance(nearest_station, warehouse) / current_uav.current_speed) * 3600
                    print(
                        f"    - 从充电站返回仓库: 距离{distance(nearest_station, warehouse):.2f}km, 耗时{return_time / 3600:.2f}小时")
                else:
                    return_time = (return_dist / current_uav.current_speed) * 3600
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

    # 统计无人机群充电总次数和详细信息
    total_charging_count = 0
    active_uavs = 0  # 有任务的无人机数量
    charging_details = []
    
    for uav_idx, uav in enumerate(uavs):
        charging_count = len(uav.actual_charge_log)
        total_charging_count += charging_count
        if solution[uav_idx]:  # 如果该无人机有任务
            active_uavs += 1
            if charging_count > 0:
                charging_details.append(f"无人机{uav_idx}: {charging_count}次")
    
    print(f"\n总飞行距离：{total_dist:.2f}km")
    print(f"无人机群充电总次数：{total_charging_count}次")
    if active_uavs > 0:
        avg_charging = total_charging_count / active_uavs
        print(f"活跃无人机平均充电次数：{avg_charging:.1f}次")
    
    if charging_details:
        print(f"充电详情：{', '.join(charging_details)}")
    else:
        print("充电详情：无无人机需要充电")
    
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
        # 计算纯飞行时间
        total_flight_time = 0
        for uav_idx, uav_tasks in enumerate(solution):
            if not uav_tasks:
                continue

            current_pos = warehouse
            current_battery = uavs[uav_idx].max_battery
            current_uav = uavs[uav_idx]

            # 如果有任务，加入第一次从仓库起飞的垂直时间
            if uav_tasks:
                # 使用实际的起飞和降落速度
                total_flight_time += current_uav.flight_height / current_uav.takeoff_speed * 3600  # 起飞时间
                total_flight_time += current_uav.flight_height / current_uav.landing_speed * 3600  # 降落时间

            for task in sorted(uav_tasks, key=lambda t: t.dronetime_ts):
                # 更新UAV负载并调整速度
                current_uav.update_load(task.order_cnt)

                # 计算到任务起点的距离
                to_sender_dist = distance(current_pos, task.sender)
                task_execution_dist = distance(task.sender, task.receiver)

                # 检查电量是否足够
                if current_battery < (to_sender_dist + task_execution_dist) + 0.2 * current_uav.max_battery:
                    # 找到最近的充电站
                    nearest_station, return_dist = find_nearest_charging_station(current_pos, charging_stations)
                    # 添加飞往充电站的时间（包括起降）
                    total_flight_time += (return_dist / current_uav.current_speed) * 3600
                    # 充电站起降时间
                    total_flight_time += current_uav.flight_height / current_uav.takeoff_speed * 3600  # 起飞
                    total_flight_time += current_uav.flight_height / current_uav.landing_speed * 3600  # 降落
                    current_battery -= return_dist

                    # 从充电站飞往任务起点
                    station_to_sender_dist = distance(nearest_station, task.sender)
                    total_flight_time += (station_to_sender_dist / current_uav.current_speed) * 3600
                    # 从充电站起飞降落
                    total_flight_time += current_uav.flight_height / current_uav.takeoff_speed * 3600  # 起飞
                    total_flight_time += current_uav.flight_height / current_uav.landing_speed * 3600  # 降落
                    current_battery = current_uav.max_battery
                    current_pos = nearest_station
                else:
                    # 直接飞往任务起点
                    total_flight_time += (to_sender_dist / current_uav.current_speed) * 3600

                # 执行任务飞行时间（使用实际的起飞降落速度）
                total_flight_time += (task_execution_dist / current_uav.current_speed) * 3600
                # 任务起点和终点的起降时间
                total_flight_time += (current_uav.flight_height / current_uav.takeoff_speed +
                                      current_uav.flight_height / current_uav.landing_speed) * 3600 * 2

                current_battery -= (to_sender_dist + task_execution_dist)
                current_pos = task.receiver

            # 返回仓库的时间
            return_dist = distance(current_pos, warehouse)
            if current_battery < return_dist:
                # 如果电量不足，需要先充电
                nearest_station, charge_dist = find_nearest_charging_station(current_pos, charging_stations)
                total_flight_time += (charge_dist / current_uav.current_speed) * 3600
                # 充电站起降时间
                total_flight_time += current_uav.flight_height / current_uav.takeoff_speed * 3600  # 起飞
                total_flight_time += current_uav.flight_height / current_uav.landing_speed * 3600  # 降落
                current_battery = current_uav.max_battery

                # 从充电站返回仓库
                station_to_warehouse_dist = distance(nearest_station, warehouse)
                total_flight_time += (station_to_warehouse_dist / current_uav.current_speed) * 3600
                # 最后降落时间
                total_flight_time += current_uav.flight_height / current_uav.landing_speed * 3600
            else:
                # 直接返回仓库
                total_flight_time += (return_dist / current_uav.current_speed) * 3600
                # 最后降落时间
                total_flight_time += current_uav.flight_height / current_uav.landing_speed * 3600

        print(f"纯飞行总时长：{total_flight_time / 3600:.2f}小时")

    # 不管是否有可行路径，都显示任务点和充电站选址点
    visualize_path(solution, uavs, tasks, warehouse, charging_stations)



