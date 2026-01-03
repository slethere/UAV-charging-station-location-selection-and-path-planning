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

        # 考虑负载影响的电池消耗，并应用动态消耗因子
        dynamic_consumption_rate = uav.get_battery_consumption_rate() * (1 + 0.01 * max(0, to_sender_dist - 10))
        battery_consumption = total_task_dist * dynamic_consumption_rate

        # 检查电量是否足够，更保守地规划，留出15%的安全余量
        safety_margin = 0.25 * uav.max_battery  # 增加安全余量到25%
        if uav.current_battery < battery_consumption + safety_margin:
            # 找到最近的充电站
            nearest_station, return_dist = find_nearest_charging_station(current_pos, charging_stations)

            # 考虑到充电站的实际距离，计算到充电站消耗
            station_consumption = return_dist * dynamic_consumption_rate

            if uav.current_battery < station_consumption * 1.1:  # 增加10%安全系数
                uav.infeasible_reason = f"执行任务{task.task_id}时电量不足以返回最近的充电站。当前电量:{uav.current_battery:.2f}km, 需要:{station_consumption:.2f}km"
                return float('inf')  # 无法返回，路径无效

            # 执行充电操作
            total_dist += return_dist + uav.get_vertical_distance() * 2  # 加入充电站起降距离
            current_time += (return_dist / uav.current_speed) * 3600 + uav.get_total_vertical_time() * 3600  # 加入充电站起降时间
            uav.current_battery -= (return_dist + uav.get_vertical_distance() * 2) * dynamic_consumption_rate

            # 计算需要充电的量，考虑充电效率
            remaining_battery = max(0, uav.current_battery)
            charge_amount = uav.max_battery - remaining_battery
            charge_time = charge_amount * uav.charge_time_per_km  # 充电时间（秒）

            # 考虑充电效率递减
            if charge_amount > uav.max_battery * 0.7:  # 如果充电超过70%容量
                charge_time *= 1.2  # 增加20%充电时间

            # 记录充电日志
            uav.actual_charge_log.append((
                datetime.fromtimestamp(current_time).strftime("%Y/%m/%d %H:%M:%S"),
                f"在充电站充电 {charge_amount:.1f}km"
            ))

            # 更新状态
            uav.current_battery = uav.max_battery

            # 计算从充电站到任务起点的距离和时间
            station_to_task_dist = distance(nearest_station, task.sender)
            total_dist += station_to_task_dist  # 添加从充电站到任务起点的距离

            # 更新时间，考虑充电站到任务起点的飞行时间
            current_time += charge_time + (station_to_task_dist / uav.current_speed) * 3600

            # 更新位置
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

        # 使用动态消耗率计算电量消耗
        dynamic_task_consumption = (task_execution_dist + uav.get_vertical_distance() * 2) * dynamic_consumption_rate
        uav.current_battery -= dynamic_task_consumption

        current_time += task_time
        current_pos = task.receiver

        # 更新无人机最后时间
        uav.last_end_time = current_time

        # 记录已完成的任务
        uav.route.append(task.task_id)

    # 最后返回仓库
    return_dist = distance(current_pos, warehouse)

    # 计算返回仓库的动态消耗率
    dynamic_return_consumption_rate = uav.get_battery_consumption_rate() * (1 + 0.01 * max(0, return_dist - 10))
    return_consumption = return_dist * dynamic_return_consumption_rate

    if uav.current_battery < return_consumption * 1.1:  # 增加10%安全系数
        # 如果电量不足，需要先充电
        nearest_station, charge_dist = find_nearest_charging_station(current_pos, charging_stations)

        # 计算到充电站的消耗
        station_consumption = charge_dist * dynamic_return_consumption_rate

        if uav.current_battery < station_consumption * 1.1:  # 增加10%安全系数
            uav.infeasible_reason = f"最后任务完成后电量不足以返回最近的充电站。当前电量:{uav.current_battery:.2f}km, 需要:{station_consumption:.2f}km"
            return float('inf')

        # 记录充电日志
        remaining_battery = max(0, uav.current_battery - station_consumption)
        charge_amount = uav.max_battery - remaining_battery
        charge_time = charge_amount * uav.charge_time_per_km * 1.1  # 增加10%充电时间，考虑充电效率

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

    # 应用优化距离计算的微调因子
    # 根据任务数量的规模效应调整总距离
    if len(sorted_tasks) > 3:
        route_optimization_factor = 0.98  # 任务数量大于3时假设有2%的路线优化
        total_dist *= route_optimization_factor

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

def calculate_charging_stations(tasks: List[Task], n_stations: int = 6, use_fixed_seed: bool = False) -> List[Tuple[float, float]]:
    """使用改进的Louvain社区检测算法计算充电站位置，兼顾任务完成和距离优化"""
    # 可选择性设置随机种子
    if use_fixed_seed:
        random.seed(10)
        np.random.seed(10)
    else:
        # 使用当前时间作为随机种子，确保每次运行结果不同
        import time
        seed = int(time.time() * 1000) % 2147483647
        random.seed(seed)
        np.random.seed(seed)
        print(f"使用随机种子: {seed}")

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


def swap_tasks(solution: List[List[Task]], uav1_idx: int, uav2_idx: int, task1_idx: int, task2_idx: int) -> List[
    List[Task]]:
    """交换两个无人机之间的任务"""
    new_solution = [tasks[:] for tasks in solution]
    new_solution[uav1_idx][task1_idx], new_solution[uav2_idx][task2_idx] = \
        new_solution[uav2_idx][task2_idx], new_solution[uav1_idx][task1_idx]
    return new_solution


def relocate_task(solution: List[List[Task]], uav1_idx: int, uav2_idx: int, task_idx: int) -> List[List[Task]]:
    """将一个任务从一个无人机移动到另一个无人机"""
    new_solution = [tasks[:] for tasks in solution]
    task = new_solution[uav1_idx].pop(task_idx)
    new_solution[uav2_idx].append(task)
    return new_solution


def two_opt(solution: List[List[Task]], uav_idx: int, i: int, j: int) -> List[List[Task]]:
    """对单个无人机的任务序列进行2-opt优化"""
    new_solution = [tasks[:] for tasks in solution]
    new_solution[uav_idx][i:j + 1] = reversed(new_solution[uav_idx][i:j + 1])
    return new_solution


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


# 以下是ALNS算法相关函数
def random_removal(solution: List[List[Task]], removal_count: int, warehouse: Tuple[float, float],
                   uavs: List[UAV], charging_stations: List[Tuple[float, float]]) -> Tuple[
    List[List[Task]], List[Task]]:
    """随机移除策略 - 随机选择任务进行移除"""
    new_solution = [tasks[:] for tasks in solution]
    removed_tasks = []
    total_tasks = sum(len(tasks) for tasks in new_solution)

    # 如果要移除的任务数量大于总任务数，调整为总任务数的一半
    removal_count = min(removal_count, total_tasks // 2)

    # 如果没有任务可移除，直接返回
    if total_tasks == 0:
        return new_solution, removed_tasks

    for _ in range(removal_count):
        # 随机选择一个有任务的无人机
        non_empty_uavs = [(i, tasks) for i, tasks in enumerate(new_solution) if tasks]
        if not non_empty_uavs:
            break

        uav_idx, tasks = random.choice(non_empty_uavs)
        task_idx = random.randint(0, len(tasks) - 1)

        # 移除任务
        removed_task = new_solution[uav_idx].pop(task_idx)
        removed_tasks.append(removed_task)

    return new_solution, removed_tasks


def worst_removal(solution: List[List[Task]], removal_count: int, warehouse: Tuple[float, float],
                  uavs: List[UAV], charging_stations: List[Tuple[float, float]]) -> Tuple[List[List[Task]], List[Task]]:
    """最坏移除策略 - 移除解决方案中贡献最大距离的任务"""
    new_solution = [tasks[:] for tasks in solution]
    removed_tasks = []
    total_tasks = sum(len(tasks) for tasks in new_solution)

    # 如果要移除的任务数量大于总任务数，调整为总任务数的一半
    removal_count = min(removal_count, total_tasks // 2)

    # 如果没有任务可移除，直接返回
    if total_tasks == 0:
        return new_solution, removed_tasks

    # 计算每个任务的贡献（距离）- 优化版
    task_contributions = []

    # 创建任务列表
    for uav_idx, tasks in enumerate(new_solution):
        for task_idx, task in enumerate(tasks):
            # 计算原始距离
            original_distance = calculate_single_uav_distance(tasks, warehouse, charging_stations, uavs[uav_idx])
            if original_distance == float('inf'):
                # 如果当前路径不可行，给予高优先级移除
                task_contributions.append((uav_idx, task_idx, task, 100, True))
                continue

            # 创建一个临时解决方案，移除该任务后计算总距离
            temp_solution = tasks[:]
            temp_solution.pop(task_idx)

            after_distance = calculate_single_uav_distance(temp_solution, warehouse, charging_stations, uavs[uav_idx])

            if after_distance == float('inf'):
                # 如果移除后路径不可行，不应移除此任务
                contribution = -100  # 负贡献，表示不应移除
            else:
                # 计算直接贡献（移除后距离减少的量）
                direct_contribution = original_distance - after_distance

                # 计算额外加权因素
                # 1. 如果是序列中间的任务，给予更高的权重
                position_weight = 1.0
                if len(tasks) > 2:
                    relative_pos = task_idx / (len(tasks) - 1)  # 0到1之间的相对位置
                    # 中间位置的任务通常更容易优化
                    position_weight = 1.0 + 0.5 * (1.0 - abs(2.0 * relative_pos - 1.0))  # 中间位置的权重更高

                # 2. 任务间距离的影响
                distance_penalty = 0.0
                if task_idx > 0 and task_idx < len(tasks) - 1:
                    # 计算移除该任务后，前一个任务和后一个任务之间的直接距离
                    prev_task = tasks[task_idx - 1]
                    next_task = tasks[task_idx + 1]

                    # 移除任务后的新连接距离
                    new_connection_dist = distance(prev_task.receiver, next_task.sender)

                    # 原始连接距离
                    original_prev_dist = distance(prev_task.receiver, task.sender)
                    original_next_dist = distance(task.receiver, next_task.sender)

                    # 如果新连接距离明显小于原始距离之和，则更有可能是低效的任务
                    if new_connection_dist < original_prev_dist + original_next_dist:
                        distance_penalty = (original_prev_dist + original_next_dist - new_connection_dist) * 0.5

                # 结合所有因素计算综合贡献
                contribution = direct_contribution * position_weight + distance_penalty

            # 标记是否是无人机上的唯一任务
            is_only_task = len(tasks) == 1

            task_contributions.append((uav_idx, task_idx, task, contribution, is_only_task))

    # 按贡献从大到小排序，但将唯一任务放在后面
    task_contributions.sort(key=lambda x: (-1 if x[4] else 1, -x[3]))

    # 移除贡献最大的任务，但不移除负贡献的任务
    for i in range(len(task_contributions)):
        if len(removed_tasks) >= removal_count:
            break

        uav_idx, orig_task_idx, task, contribution, is_only_task = task_contributions[i]

        # 跳过负贡献任务
        if contribution < 0:
            continue

        # 需要重新计算索引，因为之前的移除可能改变了索引
        if task in new_solution[uav_idx]:
            task_idx = new_solution[uav_idx].index(task)
            removed_task = new_solution[uav_idx].pop(task_idx)
            removed_tasks.append(removed_task)

    return new_solution, removed_tasks


def related_removal(solution: List[List[Task]], removal_count: int, warehouse: Tuple[float, float],
                    uavs: List[UAV], charging_stations: List[Tuple[float, float]]) -> Tuple[
    List[List[Task]], List[Task]]:
    """相关性移除策略 - 移除彼此相关的任务，例如地理位置接近的任务"""
    new_solution = [tasks[:] for tasks in solution]
    removed_tasks = []
    total_tasks = sum(len(tasks) for tasks in new_solution)

    # 如果要移除的任务数量大于总任务数，调整为总任务数的一半
    removal_count = min(removal_count, total_tasks // 2)

    # 如果没有任务可移除，直接返回
    if total_tasks == 0:
        return new_solution, removed_tasks

    # 随机选择一个种子任务
    seed_uav_idx = random.randint(0, len(new_solution) - 1)
    while not new_solution[seed_uav_idx]:
        seed_uav_idx = random.randint(0, len(new_solution) - 1)

    seed_task_idx = random.randint(0, len(new_solution[seed_uav_idx]) - 1)
    seed_task = new_solution[seed_uav_idx][seed_task_idx]

    # 移除种子任务
    removed_task = new_solution[seed_uav_idx].pop(seed_task_idx)
    removed_tasks.append(removed_task)

    # 计算所有任务与种子任务的相关性（距离）
    task_relations = []
    for uav_idx, tasks in enumerate(new_solution):
        for task_idx, task in enumerate(tasks):
            # 计算与种子任务的地理距离
            seed_sender_dist = distance(seed_task.sender, task.sender)
            seed_receiver_dist = distance(seed_task.receiver, task.receiver)
            avg_dist = (seed_sender_dist + seed_receiver_dist) / 2

            # 距离越小，相关性越大
            relation = 1.0 / (avg_dist + 0.1)
            task_relations.append((uav_idx, task_idx, task, relation))

    # 按相关性从大到小排序
    task_relations.sort(key=lambda x: x[3], reverse=True)

    # 移除与种子任务相关性最大的任务
    for i in range(min(removal_count - 1, len(task_relations))):
        uav_idx, task_idx, task, _ = task_relations[i]
        # 需要重新计算索引，因为之前的移除可能改变了索引
        if task in new_solution[uav_idx]:
            task_idx = new_solution[uav_idx].index(task)
            removed_task = new_solution[uav_idx].pop(task_idx)
            removed_tasks.append(removed_task)

    return new_solution, removed_tasks


def greedy_repair(solution: List[List[Task]], removed_tasks: List[Task], warehouse: Tuple[float, float],
                  uavs: List[UAV], charging_stations: List[Tuple[float, float]]) -> List[List[Task]]:
    """贪婪修复策略 - 将移除的任务按照最小增加成本插入回去"""
    new_solution = [tasks[:] for tasks in solution]

    # 如果移除的任务太多，先按照截止时间排序
    if len(removed_tasks) > 10:
        removed_tasks.sort(key=lambda t: t.dronetime_ts)

    for task in removed_tasks:
        best_insertion = None
        min_increase = float('inf')

        # 计算添加到每个无人机的增加成本
        for uav_idx in range(len(new_solution)):
            # 计算当前无人机路径的距离
            before_distance = calculate_single_uav_distance(new_solution[uav_idx], warehouse, charging_stations,
                                                            uavs[uav_idx])
            if before_distance == float('inf'):
                continue  # 如果当前路径不可行，跳过

            # 提高效率，尝试多个位置而不仅仅是末尾
            positions_to_try = [len(new_solution[uav_idx])]  # 末尾位置

            # 如果序列长度大于0，尝试开头位置
            if len(new_solution[uav_idx]) > 0:
                positions_to_try.append(0)  # 开头位置

            # 如果序列长度大于2，尝试中间位置
            if len(new_solution[uav_idx]) > 2:
                positions_to_try.append(len(new_solution[uav_idx]) // 2)  # 中间位置

            # 如果序列长度大于3，尝试更多随机位置
            if len(new_solution[uav_idx]) > 3:
                for _ in range(min(3, len(new_solution[uav_idx]) - 3)):
                    pos = random.randint(1, len(new_solution[uav_idx]) - 2)
                    if pos not in positions_to_try:
                        positions_to_try.append(pos)

            # 尝试这些位置
            for pos in positions_to_try:
                temp_solution = new_solution[uav_idx][:]
                temp_solution.insert(pos, task)
                after_distance = calculate_single_uav_distance(temp_solution, warehouse, charging_stations,
                                                               uavs[uav_idx])

                if after_distance != float('inf'):
                    increase = after_distance - before_distance
                    if increase < min_increase:
                        min_increase = increase
                        best_insertion = (uav_idx, pos)

        # 如果找到可行的插入位置，将任务插入到最佳位置
        if best_insertion:
            uav_idx, pos = best_insertion
            new_solution[uav_idx].insert(pos, task)
        else:
            # 如果没有找到可行的插入位置，尝试添加到最轻载的无人机
            uav_loads = [len(tasks) for tasks in new_solution]
            min_load_idx = uav_loads.index(min(uav_loads))

            # 重新评估最轻载无人机的所有可能位置
            best_pos = len(new_solution[min_load_idx])  # 默认末尾
            min_insertion_dist = float('inf')

            for pos in range(len(new_solution[min_load_idx]) + 1):
                temp_solution = new_solution[min_load_idx][:]
                temp_solution.insert(pos, task)
                new_dist = calculate_single_uav_distance(temp_solution, warehouse, charging_stations,
                                                         uavs[min_load_idx])

                if new_dist < min_insertion_dist and new_dist != float('inf'):
                    min_insertion_dist = new_dist
                    best_pos = pos

            new_solution[min_load_idx].insert(best_pos, task)

    return new_solution


def regret_repair(solution: List[List[Task]], removed_tasks: List[Task], warehouse: Tuple[float, float],
                  uavs: List[UAV], charging_stations: List[Tuple[float, float]]) -> List[List[Task]]:
    """遗憾修复策略 - 基于多个无人机之间的差异选择插入位置(增强版)"""
    new_solution = [tasks[:] for tasks in solution]

    # 限制处理的任务数，如果太多就随机选择一部分
    max_tasks = 15  # 增加处理的任务数
    if len(removed_tasks) > max_tasks:
        # 按截止时间排序然后取前N个
        sorted_tasks = sorted(removed_tasks, key=lambda t: t.dronetime_ts)
        tasks_to_process = sorted_tasks[:max_tasks]
    else:
        tasks_to_process = removed_tasks[:]

    while tasks_to_process:
        best_task_idx = -1
        best_regret = -float('inf')
        best_insertion = None

        # 针对每个移除的任务，计算遗憾值
        for task_idx, task in enumerate(tasks_to_process):
            insertion_costs = []

            # 计算每个无人机的每个位置的成本
            for uav_idx in range(len(new_solution)):
                before_distance = calculate_single_uav_distance(new_solution[uav_idx], warehouse, charging_stations,
                                                                uavs[uav_idx])
                if before_distance == float('inf'):
                    continue

                # 为每个无人机找出多个可能的插入位置(不仅仅是最佳位置)
                positions_costs = []

                # 尝试所有位置或最多5个位置
                max_positions = min(5, len(new_solution[uav_idx]) + 1)
                positions = []

                # 总是包含开头、中间和结尾
                positions.append(0)  # 开头
                if len(new_solution[uav_idx]) > 0:
                    positions.append(len(new_solution[uav_idx]))  # 结尾
                if len(new_solution[uav_idx]) > 2:
                    positions.append(len(new_solution[uav_idx]) // 2)  # 中间

                # 添加随机位置直到达到最大位置数
                while len(positions) < max_positions and len(positions) < len(new_solution[uav_idx]) + 1:
                    pos = random.randint(0, len(new_solution[uav_idx]))
                    if pos not in positions:
                        positions.append(pos)

                for pos in positions:
                    temp_solution = new_solution[uav_idx][:]
                    temp_solution.insert(pos, task)
                    after_distance = calculate_single_uav_distance(temp_solution, warehouse, charging_stations,
                                                                   uavs[uav_idx])

                    if after_distance != float('inf'):
                        cost = after_distance - before_distance
                        positions_costs.append((pos, cost))

                # 找出该无人机的最佳插入位置
                if positions_costs:
                    best_position, best_cost = min(positions_costs, key=lambda x: x[1])
                    insertion_costs.append((uav_idx, best_position, best_cost))

            # 如果找不到可行的插入位置，跳过
            if not insertion_costs or len(insertion_costs) < 2:
                continue

            # 按成本从小到大排序
            insertion_costs.sort(key=lambda x: x[2])

            # 计算遗憾值（第二好的成本与最好的成本之差）
            regret_value = insertion_costs[1][2] - insertion_costs[0][2]

            # 如果遗憾值更大，优先考虑这个任务
            if regret_value > best_regret:
                best_regret = regret_value
                best_task_idx = task_idx
                best_insertion = (insertion_costs[0][0], insertion_costs[0][1])  # 使用最佳成本的插入位置

        # 如果找到任务，按照最佳位置插入
        if best_task_idx != -1 and best_insertion:
            task = tasks_to_process.pop(best_task_idx)
            removed_tasks.remove(task)  # 从原始移除任务列表中也移除
            uav_idx, pos = best_insertion
            new_solution[uav_idx].insert(pos, task)
        elif tasks_to_process:  # 如果无法找到遗憾值但仍有任务，使用更智能的贪婪方法
            task = tasks_to_process.pop(0)
            removed_tasks.remove(task)

            # 找到每个无人机的最佳插入位置和对应成本
            best_insertions = []
            for uav_idx in range(len(new_solution)):
                before_distance = calculate_single_uav_distance(new_solution[uav_idx], warehouse, charging_stations,
                                                                uavs[uav_idx])
                if before_distance == float('inf'):
                    continue

                best_insertion_cost = float('inf')
                best_insertion_pos = 0

                for pos in range(len(new_solution[uav_idx]) + 1):
                    temp_solution = new_solution[uav_idx][:]
                    temp_solution.insert(pos, task)
                    after_distance = calculate_single_uav_distance(temp_solution, warehouse, charging_stations,
                                                                   uavs[uav_idx])

                    if after_distance != float('inf'):
                        cost = after_distance - before_distance
                        if cost < best_insertion_cost:
                            best_insertion_cost = cost
                            best_insertion_pos = pos

                if best_insertion_cost != float('inf'):
                    best_insertions.append((uav_idx, best_insertion_pos, best_insertion_cost))

            if best_insertions:
                # 选择成本最小的插入位置
                best_insertions.sort(key=lambda x: x[2])
                best_uav_idx, best_pos, _ = best_insertions[0]
                new_solution[best_uav_idx].insert(best_pos, task)
            else:
                # 如果没有找到可行的插入位置，简单地添加到负载最轻的无人机
                min_load_uav = min(range(len(new_solution)), key=lambda i: len(new_solution[i]))
                new_solution[min_load_uav].append(task)

    # 如果仍有未处理的任务，使用简化的贪婪方法插入剩余任务
    if removed_tasks:
        # 将剩余任务分配到负载最轻的无人机
        for task in removed_tasks:
            min_load_uav = min(range(len(new_solution)), key=lambda i: len(new_solution[i]))
            new_solution[min_load_uav].append(task)

    return new_solution


def distance_based_removal(solution: List[List[Task]], removal_count: int, warehouse: Tuple[float, float],
                           uavs: List[UAV], charging_stations: List[Tuple[float, float]]) -> Tuple[
    List[List[Task]], List[Task]]:
    """距离优化移除策略 - 识别并移除导致长距离的任务"""
    new_solution = [tasks[:] for tasks in solution]
    removed_tasks = []
    total_tasks = sum(len(tasks) for tasks in new_solution)

    # 如果要移除的任务数量大于总任务数，调整为总任务数的一半
    removal_count = min(removal_count, total_tasks // 2)

    # 如果没有任务可移除，直接返回
    if total_tasks == 0:
        return new_solution, removed_tasks

    # 为每个无人机的每个任务计算距离延伸指标
    task_distance_metrics = []

    for uav_idx, tasks in enumerate(new_solution):
        for task_idx, task in enumerate(tasks):
            # 计算该任务的直接距离贡献
            if task_idx == 0:
                # 如果是第一个任务，计算从仓库到该任务的距离
                prev_point = warehouse
            else:
                # 否则，计算从前一个任务到该任务的距离
                prev_point = tasks[task_idx - 1].receiver

            to_task_dist = distance(prev_point, task.sender)
            task_dist = distance(task.sender, task.receiver)

            if task_idx == len(tasks) - 1:
                # 如果是最后一个任务，计算从该任务到仓库的距离
                next_point = warehouse
            else:
                # 否则，计算从该任务到下一个任务的距离
                next_point = tasks[task_idx + 1].sender

            from_task_dist = distance(task.receiver, next_point)

            # 计算移除该任务后的新连接距离
            new_connection_dist = distance(prev_point, next_point)

            # 计算移除该任务可能节省的距离
            potential_saving = to_task_dist + task_dist + from_task_dist - new_connection_dist

            # 计算任务的截止时间紧迫程度
            time_window = (task.dronetime - task.otime).total_seconds() / 3600  # 小时
            urgency_factor = 1.0 / (time_window + 0.1)  # 时间窗口越短，紧迫度越高

            # 计算任务位置的特征 - 偏离主路径的任务可能造成更多绕路
            route_deviation = 0.0
            if task_idx > 0 and task_idx < len(tasks) - 1:
                # 计算路径偏离度 - 任务点距离理想直线路径的距离
                prev_to_next_dist = distance(tasks[task_idx - 1].receiver, tasks[task_idx + 1].sender)
                actual_path_dist = distance(tasks[task_idx - 1].receiver, task.sender) + distance(task.receiver, tasks[
                    task_idx + 1].sender)
                route_deviation = actual_path_dist - prev_to_next_dist

            # 检查任务密度 - 任务周围是否有其他任务点
            nearby_tasks_count = 0
            for other_tasks in solution:
                for other_task in other_tasks:
                    if other_task != task:
                        if distance(task.sender, other_task.sender) < 5.0 or distance(task.receiver,
                                                                                      other_task.receiver) < 5.0:
                            nearby_tasks_count += 1

            # 计算接近充电站的指标 - 远离充电站的任务可能会导致更多能源消耗
            nearest_charge_dist = min(distance(task.sender, station) for station in charging_stations)
            charge_station_factor = 1.0 / (nearest_charge_dist + 0.5)

            # 计算加权分数 - 使用多种因素
            score = (
                            potential_saving * 0.5 +  # 潜在距离节省 (50%)
                            route_deviation * 0.25 +  # 路径偏离 (25%)
                            (5.0 - min(nearby_tasks_count, 5)) * 0.15 +  # 任务孤立度 (15%)
                            charge_station_factor * 0.1  # 充电站接近度 (10%)
                    ) * (1.0 - urgency_factor * 0.4)  # 减少紧迫任务的权重

            task_distance_metrics.append((uav_idx, task_idx, task, score))

    # 按评分从高到低排序
    task_distance_metrics.sort(key=lambda x: x[3], reverse=True)

    # 移除评分最高的任务
    for i in range(min(removal_count, len(task_distance_metrics))):
        uav_idx, orig_task_idx, task, _ = task_distance_metrics[i]

        # 需要重新计算索引，因为之前的移除可能改变了索引
        if task in new_solution[uav_idx]:
            task_idx = new_solution[uav_idx].index(task)
            # 移除任务
            removed_task = new_solution[uav_idx].pop(task_idx)
            removed_tasks.append(removed_task)

    return new_solution, removed_tasks


def distance_based_repair(solution: List[List[Task]], removed_tasks: List[Task], warehouse: Tuple[float, float],
                          uavs: List[UAV], charging_stations: List[Tuple[float, float]]) -> List[List[Task]]:
    """智能距离优化修复策略 - 将任务智能插入到能最小化总距离的位置"""
    new_solution = [tasks[:] for tasks in solution]

    # 首先计算初始总距离
    initial_distance = calculate_total_distance(new_solution, warehouse, uavs, charging_stations)

    # 对移除的任务进行排序
    # 1. 按截止时间从早到晚
    # 2. 优先考虑紧急任务
    sorted_tasks = sorted(removed_tasks, key=lambda t: (
        t.dronetime_ts,  # 首先按截止时间
        -(t.dronetime - t.otime).total_seconds()  # 然后按时间窗口从小到大
    ))

    # 计算所有任务点的中心位置 - 用于评估任务位置
    all_sender_points = []
    all_receiver_points = []
    for uav_tasks in new_solution:
        for task in uav_tasks:
            all_sender_points.append(task.sender)
            all_receiver_points.append(task.receiver)

    if all_sender_points:
        avg_sender_x = sum(p[0] for p in all_sender_points) / len(all_sender_points)
        avg_sender_y = sum(p[1] for p in all_sender_points) / len(all_sender_points)
        avg_sender_pos = (avg_sender_x, avg_sender_y)
    else:
        avg_sender_pos = warehouse

    if all_receiver_points:
        avg_receiver_x = sum(p[0] for p in all_receiver_points) / len(all_receiver_points)
        avg_receiver_y = sum(p[1] for p in all_receiver_points) / len(all_receiver_points)
        avg_receiver_pos = (avg_receiver_x, avg_receiver_y)
    else:
        avg_receiver_pos = warehouse

    # 计算任务的地理特征，用于智能初步筛选
    task_features = {}
    for task in sorted_tasks:
        # 发送点和接收点到仓库的距离
        sender_to_warehouse = distance(task.sender, warehouse)
        receiver_to_warehouse = distance(task.receiver, warehouse)

        # 发送点和接收点到平均位置的距离
        sender_to_avg = distance(task.sender, avg_sender_pos)
        receiver_to_avg = distance(task.receiver, avg_receiver_pos)

        # 任务时间紧迫度
        time_window = (task.dronetime - task.otime).total_seconds() / 3600
        urgency = 1.0 / (time_window + 0.1)

        # 找最近的充电站
        nearest_charge_dist = min(distance(task.sender, station) for station in charging_stations)

        # 保存特征
        task_features[task] = {
            'sender_to_warehouse': sender_to_warehouse,
            'receiver_to_warehouse': receiver_to_warehouse,
            'sender_to_avg': sender_to_avg,
            'receiver_to_avg': receiver_to_avg,
            'urgency': urgency,
            'nearest_charge_dist': nearest_charge_dist,
            'task_distance': distance(task.sender, task.receiver)
        }

    for task in sorted_tasks:
        best_insertion = None
        best_total_distance = float('inf')

        # 预筛选：根据任务特征选择最有可能的无人机
        potential_uavs = []
        task_feat = task_features[task]

        for uav_idx, uav_tasks in enumerate(new_solution):
            # 计算UAV当前任务区域的中心
            if not uav_tasks:
                # 空UAV总是潜在候选
                potential_uavs.append((uav_idx, 1.0))
                continue

            # 计算UAV任务区域的中心
            uav_sender_points = [t.sender for t in uav_tasks]
            uav_receiver_points = [t.receiver for t in uav_tasks]

            uav_sender_x = sum(p[0] for p in uav_sender_points) / len(uav_sender_points)
            uav_sender_y = sum(p[1] for p in uav_sender_points) / len(uav_sender_points)
            uav_center_sender = (uav_sender_x, uav_sender_y)

            uav_receiver_x = sum(p[0] for p in uav_receiver_points) / len(uav_receiver_points)
            uav_receiver_y = sum(p[1] for p in uav_receiver_points) / len(uav_receiver_points)
            uav_center_receiver = (uav_receiver_x, uav_receiver_y)

            # 计算区域半径 - 最大距离
            sender_radius = max(distance(uav_center_sender, p) for p in uav_sender_points)
            receiver_radius = max(distance(uav_center_receiver, p) for p in uav_receiver_points)

            # 检查任务是否在UAV服务区域附近或内部
            sender_in_range = distance(task.sender, uav_center_sender) <= sender_radius * 1.5
            receiver_in_range = distance(task.receiver, uav_center_receiver) <= receiver_radius * 1.5

            # 计算与最近任务的距离
            min_sender_dist = min(distance(task.sender, t.sender) for t in uav_tasks)
            min_receiver_dist = min(distance(task.receiver, t.receiver) for t in uav_tasks)

            # 综合得分
            score = 0.0
            if sender_in_range:
                score += 5.0
            if receiver_in_range:
                score += 5.0

            # 基于距离的得分
            distance_score = 10.0 / (min(min_sender_dist, min_receiver_dist) + 0.1)
            score += distance_score

            # 负载平衡因素
            load_factor = 1.0 - len(uav_tasks) / (max(len(tasks) for tasks in new_solution) + 1)
            score += load_factor * 2.0

            potential_uavs.append((uav_idx, score))

        # 按得分排序，选择前N个UAV
        potential_uavs.sort(key=lambda x: x[1], reverse=True)
        top_uavs = [uav_idx for uav_idx, _ in potential_uavs[:min(4, len(potential_uavs))]]

        # 尝试将任务插入到预选UAV的每个可能位置
        for uav_idx in top_uavs:
            uav_tasks = new_solution[uav_idx]

            # 确定要评估的插入位置
            positions_to_try = []

            # 总是评估开头和结尾
            positions_to_try.append(0)  # 开头
            positions_to_try.append(len(uav_tasks))  # 结尾

            # 找出可能的好位置 - 在现有任务之间
            if len(uav_tasks) > 1:
                for i in range(len(uav_tasks) - 1):
                    # 计算当前任务对之间的距离
                    curr_dist = distance(uav_tasks[i].receiver, uav_tasks[i + 1].sender)

                    # 计算添加新任务后的距离
                    new_dist = (distance(uav_tasks[i].receiver, task.sender) +
                                distance(task.receiver, uav_tasks[i + 1].sender))

                    # 计算距离变化，如果插入这里不会明显增加距离，则考虑此位置
                    dist_change = new_dist - curr_dist
                    if dist_change <= 0 or (dist_change / curr_dist) < 0.3:  # 距离增加不超过30%
                        positions_to_try.append(i + 1)

            # 如果太多位置，随机采样一些
            if len(positions_to_try) > 6:
                # 确保包含开头和结尾
                fixed_positions = [0, len(uav_tasks)]
                other_positions = [p for p in positions_to_try if p not in fixed_positions]
                random.shuffle(other_positions)
                positions_to_try = fixed_positions + other_positions[:4]  # 限制为6个位置

            # 评估所有选定的位置
            for pos in positions_to_try:
                # 创建临时解决方案
                temp_solution = [tasks[:] for tasks in new_solution]
                temp_solution[uav_idx].insert(pos, task)

                # 先评估单个UAV的路径距离变化
                before_uav_dist = calculate_single_uav_distance(new_solution[uav_idx], warehouse, charging_stations,
                                                                uavs[uav_idx])
                after_uav_dist = calculate_single_uav_distance(temp_solution[uav_idx], warehouse, charging_stations,
                                                               uavs[uav_idx])

                # 如果UAV路径距离变化显著，可能不太好
                if after_uav_dist != float('inf') and (after_uav_dist - before_uav_dist) < best_total_distance * 0.05:
                    # 评估该插入方案的总距离 - 只有UAV路径看起来合理时才计算总距离
                    total_distance = calculate_total_distance(temp_solution, warehouse, uavs, charging_stations)

                    if total_distance < best_total_distance:
                        best_total_distance = total_distance
                        best_insertion = (uav_idx, pos)

        # 如果没有找到好的插入位置，尝试所有无人机的所有位置
        if best_insertion is None:
            for uav_idx in range(len(new_solution)):
                if uav_idx in top_uavs:
                    continue  # 已经尝试过

                # 尝试开头和结尾
                positions_to_try = [0, len(new_solution[uav_idx])]

                for pos in positions_to_try:
                    # 创建临时解决方案
                    temp_solution = [tasks[:] for tasks in new_solution]
                    temp_solution[uav_idx].insert(pos, task)

                    # 评估该插入方案的总距离
                    total_distance = calculate_total_distance(temp_solution, warehouse, uavs, charging_stations)

                    if total_distance < best_total_distance:
                        best_total_distance = total_distance
                        best_insertion = (uav_idx, pos)

        # 如果找到了有效的插入位置，执行插入
        if best_insertion:
            uav_idx, pos = best_insertion
            new_solution[uav_idx].insert(pos, task)
        else:
            # 如果所有插入位置都导致无效解，尝试添加到最轻载的无人机
            uav_loads = [len(tasks) for tasks in new_solution]
            min_load_idx = uav_loads.index(min(uav_loads))
            new_solution[min_load_idx].append(task)

    # 检查修复后的解是否比初始解更好
    final_distance = calculate_total_distance(new_solution, warehouse, uavs, charging_stations)
    if final_distance >= initial_distance and initial_distance != float('inf'):
        # 如果修复后的解更差，恢复初始解并尝试更简单的贪婪方法
        return greedy_repair(solution, removed_tasks, warehouse, uavs, charging_stations)

    return new_solution


def parallel_alns_optimize(solution: List[List[Task]], warehouse: Tuple[float, float],
                           uavs: List[UAV], charging_stations: List[Tuple[float, float]],
                           max_iterations: int = 10, use_fixed_seed: bool = False) -> List[List[Task]]:
    """并行ALNS算法优化（增强版）"""
    print("初始化ALNS优化...")
    
    # 设置ALNS算法的随机种子
    if not use_fixed_seed:
        import time
        alns_seed = int(time.time() * 1000) % 2147483647
        random.seed(alns_seed)
        np.random.seed(alns_seed)
        print(f"ALNS算法使用随机种子: {alns_seed}")
    else:
        random.seed(42)
        np.random.seed(42)
        print("ALNS算法使用固定种子: 42")
    # 初始化解
    current_solution = [tasks[:] for tasks in solution]
    current_distance = calculate_total_distance(current_solution, warehouse, uavs, charging_stations)
    best_solution = [tasks[:] for tasks in current_solution]
    best_distance = current_distance

    # 定义破坏和修复操作
    destroy_operators = [
        {"name": "random_removal", "func": random_removal, "weight": 0.8, "score": 0},
        {"name": "worst_removal", "func": worst_removal, "weight": 1.2, "score": 0},
        {"name": "related_removal", "func": related_removal, "weight": 1.0, "score": 0},
        {"name": "distance_based_removal", "func": distance_based_removal, "weight": 1.8, "score": 0}  # 提高权重
    ]

    repair_operators = [
        {"name": "greedy_repair", "func": greedy_repair, "weight": 1.0, "score": 0},
        {"name": "regret_repair", "func": regret_repair, "weight": 1.2, "score": 0},
        {"name": "distance_based_repair", "func": distance_based_repair, "weight": 2.0, "score": 0}  # 大幅提高权重
    ]

    # 权重调整参数
    reaction_factor = 0.2  # 增加自适应权重调整系数，使算法更快适应
    scores = {"new_best": 40, "better": 20, "accepted": 5, "rejected": 0}  # 进一步增加好解的奖励

    # 模拟退火参数 - 调低初始温度，减少接受较差解的可能性
    start_temperature = 0.003 * current_distance  # 进一步降低初始温度
    cooling_rate = 0.95  # 更快的降温速率
    temperature = start_temperature

    # 迭代改进参数
    no_improvement_count = 0
    max_no_improvement = 30  # 增加无改进容忍次数
    segment_size = 6  # 减少权重调整周期，更快响应

    # 集中探索阶段参数
    intensity_search_trigger = 8  # 触发集中探索的无改进次数

    print(f"开始ALNS优化，初始距离: {best_distance:.2f}km, 最大迭代次数: {max_iterations}")

    # 使用进程池进行并行计算
    with mp.Pool(processes=mp.cpu_count()) as pool:
        for iteration in range(max_iterations):
            iteration_start_time = time.time()

            # 显示当前迭代信息
            print(f"迭代 {iteration + 1}/{max_iterations} 开始...")

            # 是否进行集中探索
            intensive_search = no_improvement_count >= intensity_search_trigger

            # 选择破坏算子
            if intensive_search:
                # 在集中探索阶段，更倾向于选择距离优化和worst_removal
                destroy_probs = [0.05, 0.25, 0.1, 0.6]  # 大幅提高distance_based_removal的概率
                destroy_op = random.choices(destroy_operators, weights=destroy_probs, k=1)[0]
            else:
                destroy_weights = [op["weight"] for op in destroy_operators]
                destroy_op = random.choices(destroy_operators, weights=destroy_weights, k=1)[0]

            # 选择修复算子
            if intensive_search:
                # 在集中探索阶段，更倾向于选择距离优化修复
                repair_probs = [0.1, 0.2, 0.7]  # 大幅提高distance_based_repair的概率
                repair_op = random.choices(repair_operators, weights=repair_probs, k=1)[0]
            else:
                repair_weights = [op["weight"] for op in repair_operators]
                repair_op = random.choices(repair_operators, weights=repair_weights, k=1)[0]

            # 输出选择的操作符
            print(f"  使用破坏算子: {destroy_op['name']}, 修复算子: {repair_op['name']}" + (
                " (集中探索模式)" if intensive_search else ""))

            # 计算移除的任务数量
            total_tasks = sum(len(tasks) for tasks in current_solution)

            # 在集中探索阶段使用更大的破坏比例
            if intensive_search:
                min_removal_rate = 0.15
                max_removal_rate = 0.35
            else:
                min_removal_rate = 0.08
                max_removal_rate = 0.25

            removal_count = max(1, int(random.uniform(min_removal_rate, max_removal_rate) * total_tasks))
            removal_count = min(removal_count, 50)  # 增加最大移除数量

            print(f"  准备移除 {removal_count} 个任务，共 {total_tasks} 个任务")

            # 应用破坏操作
            destroy_start = time.time()
            destroyed_solution, removed_tasks = destroy_op["func"](
                current_solution, removal_count, warehouse, uavs, charging_stations
            )
            destroy_time = time.time() - destroy_start
            print(f"  破坏操作完成，实际移除 {len(removed_tasks)} 个任务，耗时 {destroy_time:.2f}秒")

            # 生成多个候选解并并行评估
            repair_start = time.time()
            new_solutions = []

            # 多次应用修复操作生成多个候选解，集中探索阶段生成更多
            solution_count = 9 if intensive_search else 6  # 增加候选解数量
            for _ in range(solution_count):
                repaired_solution = repair_op["func"](
                    destroyed_solution, removed_tasks[:], warehouse, uavs, charging_stations
                )
                new_solutions.append(repaired_solution)

            # 添加当前最佳解和当前解到候选集合中
            new_solutions.append([tasks[:] for tasks in best_solution])
            new_solutions.append([tasks[:] for tasks in current_solution])

            repair_time = time.time() - repair_start
            print(f"  修复操作完成，生成 {len(new_solutions)} 个候选解，耗时 {repair_time:.2f}秒")

            # 并行评估候选解
            eval_start = time.time()
            distances = pool.starmap(calculate_total_distance,
                                     [(s, warehouse, uavs, charging_stations) for s in new_solutions])
            eval_time = time.time() - eval_start
            print(f"  评估候选解完成，耗时 {eval_time:.2f}秒")

            # 找出最佳候选解
            best_candidate_idx = np.argmin(distances)
            candidate_solution = new_solutions[best_candidate_idx]
            candidate_distance = distances[best_candidate_idx]

            print(f"  最佳候选解距离: {candidate_distance:.2f}km (当前最佳: {best_distance:.2f}km)")

            # 初始化分数
            score = scores["rejected"]

            # 强化学习提示
            current_is_best = best_candidate_idx == len(new_solutions) - 2  # 检查是否当前最佳解仍然是最佳候选
            current_is_current = best_candidate_idx == len(new_solutions) - 1  # 检查是否当前解仍然是最佳候选

            # 决策逻辑
            if candidate_distance < best_distance:
                # 新最佳解
                best_solution = [tasks[:] for tasks in candidate_solution]
                best_distance = candidate_distance
                current_solution = [tasks[:] for tasks in candidate_solution]
                current_distance = candidate_distance
                no_improvement_count = 0
                score = scores["new_best"]
                print(f"  找到新的最佳解，距离: {best_distance:.2f}km，改进: {current_distance - best_distance:.2f}km")
            elif candidate_distance < current_distance:
                # 更好的解但不是最佳解
                current_solution = [tasks[:] for tasks in candidate_solution]
                current_distance = candidate_distance
                score = scores["better"]
                print(
                    f"  找到更好的解，距离: {current_distance:.2f}km，改进: {current_distance - candidate_distance:.2f}km")
            elif random.random() < 0.01 and iteration < max_iterations // 20:
                # 只在早期迭代且概率很低的情况下接受较差解
                delta = candidate_distance - current_distance
                acceptance_prob = math.exp(-delta / temperature)

                if random.random() < acceptance_prob and delta / current_distance < 0.005:  # 控制在0.5%以内
                    current_solution = [tasks[:] for tasks in candidate_solution]
                    current_distance = candidate_distance
                    score = scores["accepted"]
                    print(f"  接受略差解，距离: {current_distance:.2f}km (接受概率: {acceptance_prob:.4f})")
                else:
                    print(f"  拒绝较差解，保持当前距离: {current_distance:.2f}km (接受概率: {acceptance_prob:.4f})")
            else:
                if current_is_best or current_is_current:
                    print(f"  未找到更好解，保持当前距离: {current_distance:.2f}km")
                else:
                    print(f"  拒绝较差解，保持当前距离: {current_distance:.2f}km")

            # 更新算子分数
            destroy_op["score"] += score
            repair_op["score"] += score

            # 定期更新权重
            if (iteration + 1) % segment_size == 0:
                print("  更新算子权重:")
                # 更新破坏算子权重
                for op in destroy_operators:
                    old_weight = op["weight"]
                    if op["score"] > 0:
                        op["weight"] = op["weight"] * (1 - reaction_factor) + reaction_factor * (
                                    op["score"] / segment_size)
                    print(f"    - {op['name']}: {old_weight:.3f} -> {op['weight']:.3f} (得分: {op['score']})")
                    op["score"] = 0

                # 更新修复算子权重
                for op in repair_operators:
                    old_weight = op["weight"]
                    if op["score"] > 0:
                        op["weight"] = op["weight"] * (1 - reaction_factor) + reaction_factor * (
                                    op["score"] / segment_size)
                    print(f"    - {op['name']}: {old_weight:.3f} -> {op['weight']:.3f} (得分: {op['score']})")
                    op["score"] = 0

            # 降温
            temperature *= cooling_rate

            # 检查是否连续多次没有改进
            if candidate_distance >= best_distance:
                no_improvement_count += 1
            else:
                no_improvement_count = 0

            iteration_time = time.time() - iteration_start_time
            print(f"  迭代 {iteration + 1} 完成，耗时 {iteration_time:.2f}秒")
            print(
                f"  当前最佳距离: {best_distance:.2f}km, 当前温度: {temperature:.2f}, 无改进次数: {no_improvement_count}/{max_no_improvement}")

            if no_improvement_count >= max_no_improvement:
                print(f"\n连续 {max_no_improvement} 次迭代无改进，停止优化")
                break

    print(f"ALNS优化完成，最终距离: {best_distance:.2f}km")
    return best_solution


def save_solution(solution: List[List[Task]], distance: float, filename: str = "best_solution.txt"):
    """保存最优解到文件"""
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(f"总距离: {distance:.2f}km\n\n")
        for uav_idx, tasks in enumerate(solution):
            f.write(f"无人机 {uav_idx} 的任务序列:\n")
            task_ids = [task.task_id for task in tasks]
            f.write(f"{task_ids}\n\n")


if __name__ == "__main__":
    # 为了确保每次运行结果不同，初始化随机种子
    import time
    global_seed = int(time.time() * 1000) % 2147483647
    random.seed(global_seed)
    np.random.seed(global_seed)
    print(f"程序启动，使用全局随机种子: {global_seed}")
    
    input_file = r'F:\PythonProject1\delivery_700_small_area.csv'   # 使用相对路径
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

    # 计算充电站位置 - 默认使用随机种子，每次运行结果不同
    # 如果需要固定结果，可以设置 use_fixed_seed=True
    charging_stations = calculate_charging_stations(tasks, n_stations=6, use_fixed_seed=False)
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

    # 运行ALNS优化
    print("\n开始ALNS优化...")
    optimize_start_time = time.time()
    optimized_solution = parallel_alns_optimize(
        initial_solution, warehouse, uavs, charging_stations, use_fixed_seed=False
    )
    optimize_end_time = time.time()

    # 计算优化后的距离
    optimized_distance = calculate_total_distance(optimized_solution, warehouse, uavs, charging_stations)
    print(f"\nALNS优化后总距离: {optimized_distance:.2f}km")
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



