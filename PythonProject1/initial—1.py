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
from sklearn.cluster import SpectralClustering
import networkx as nx
from community import community_louvain
import matplotlib.pyplot as plt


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
            nearest_station, return_dist = find_nearest_charging_station(current_pos, charging_stations, warehouse)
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
            charge_location = "仓库" if nearest_station == warehouse else "充电站"
            uav.actual_charge_log.append((
                datetime.fromtimestamp(current_time).strftime("%Y/%m/%d %H:%M:%S"),
                f"在{charge_location}充电 {charge_amount:.1f}km"
            ))

            # 更新状态
            uav.current_battery = uav.max_battery
            total_dist += distance(nearest_station, task.sender)  # 添加从充电站到任务起点的距离
            current_time += (distance(nearest_station, task.sender) / uav.current_speed) * 3600 + charge_time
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
            current_time += (to_sender_dist / uav.current_speed) * 3600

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
        nearest_station, charge_dist = find_nearest_charging_station(current_pos, charging_stations, warehouse)
        if uav.current_battery < charge_dist * uav.get_battery_consumption_rate():
            uav.infeasible_reason = f"最后任务完成后电量不足以返回最近的充电站。当前电量:{uav.current_battery:.2f}km, 需要:{charge_dist:.2f}km"
            return float('inf')

        # 记录充电日志
        charge_amount = uav.max_battery - (uav.current_battery - charge_dist * uav.get_battery_consumption_rate())
        charge_time = charge_amount * uav.charge_time_per_km
        charge_location = "仓库" if nearest_station == warehouse else "充电站"
        uav.actual_charge_log.append((
            datetime.fromtimestamp(current_time).strftime("%Y/%m/%d %H:%M:%S"),
            f"在{charge_location}充电 {charge_amount:.1f}km"
        ))

        # 更新状态
        total_dist += charge_dist
        current_time += (charge_dist / uav.current_speed) * 3600 + charge_time

        # 如果充电地点不是仓库，还需要飞回仓库
        if nearest_station != warehouse:
            station_to_warehouse_dist = distance(nearest_station, warehouse)
            total_dist += station_to_warehouse_dist + uav.get_vertical_distance() * 2
            current_time += (
                                        station_to_warehouse_dist / uav.current_speed) * 3600 + uav.get_total_vertical_time() * 3600
        else:
            total_dist += uav.get_vertical_distance()  # 只需要加入降落距离
            current_time += uav.calculate_vertical_time(False) * 3600

        current_pos = warehouse
    else:
        total_dist += return_dist + uav.get_vertical_distance()  # 加入降落距离
        current_time += (return_dist / uav.current_speed) * 3600 + uav.calculate_vertical_time(False) * 3600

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

            # 检查是否能在截止时间前到达任务起点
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

            # 检查是否能在截止时间前到达任务起点
            if total_time > task.dronetime_ts:
                arrive_time = datetime.fromtimestamp(total_time).strftime("%Y/%m/%d %H:%M:%S")
                deadline_time = datetime.fromtimestamp(task.dronetime_ts).strftime("%Y/%m/%d %H:%M:%S")
                uavs[
                    uav_idx].infeasible_reason = f"任务{task.task_id}到达起点时间({arrive_time})超过了截止时间({deadline_time})"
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
    gmap = gmplot.GoogleMapPlotter(warehouse[1], warehouse[0], 12)

    # 绘制所有任务点（先绘制任务点，使用圆点而非标记）
    for task in all_tasks:
        # 使用小圆点标记任务起点和终点
        gmap.circle(task.sender[1], task.sender[0], radius=50, color='blue',
                    edge_width=1, face_alpha=1.0, title=f"From {task.task_id}")
        gmap.circle(task.receiver[1], task.receiver[0], radius=50, color='red',
                    edge_width=1, face_alpha=1.0, title=f"To {task.task_id}")

    # 绘制充电站 - 使用更大的圆圈并使用明亮的颜色（最后绘制以确保可见）
    for i, station in enumerate(charging_stations, 1):

        # 添加标记和标签
        gmap.marker(station[1], station[0], color='yellow', title=f'Charging Station {i}')
        # 尝试添加文本标签（如果支持）
        try:
            gmap.text(station[1], station[0], str(i), color='black', font_size=24)
        except:
            pass

    # 绘制仓库 - 使用同心圆效果

    gmap.marker(warehouse[1], warehouse[0], color='black', title='Warehouse')

    # 不再绘制路径和充电路径

    gmap.draw("task_and_station_points.html")
    webbrowser.open("task_and_station_points.html")


def calculate_charging_stations(tasks: List[Task], warehouse: Tuple[float, float], num_stations: int = 6) -> List[
    Tuple[float, float]]:
    """计算充电站位置，优化任务分配并避免与仓库重合"""
    # 设置随机种子以确保结果稳定
    random.seed(42)
    np.random.seed(42)

    # 创建任务点网络
    G = nx.Graph()

    # 添加所有任务点作为节点，并计算时间窗口和紧急程度
    for task in tasks:
        time_window = (task.dronetime - task.otime).total_seconds() / 3600  # 转换为小时
        task_dist = distance(task.sender, task.receiver)  # 计算任务距离
        distance_to_warehouse_sender = distance(task.sender, warehouse)  # 计算任务起点到仓库的距离
        distance_to_warehouse_receiver = distance(task.receiver, warehouse)  # 计算任务终点到仓库的距离

        G.add_node(f"sender_{task.task_id}",
                   pos=task.sender,
                   time_window=time_window,
                   deadline=task.dronetime_ts,
                   task_dist=task_dist,
                   order_cnt=task.order_cnt,
                   dist_to_warehouse=distance_to_warehouse_sender)
        G.add_node(f"receiver_{task.task_id}",
                   pos=task.receiver,
                   time_window=time_window,
                   deadline=task.dronetime_ts,
                   task_dist=task_dist,
                   order_cnt=task.order_cnt,
                   dist_to_warehouse=distance_to_warehouse_receiver)

    # 添加边（基于多种因素计算边权重）
    nodes = list(G.nodes(data=True))
    for i, (node1, data1) in enumerate(nodes):
        for node2, data2 in nodes[i + 1:]:
            dist = distance(data1['pos'], data2['pos'])

            # 考虑时间窗口的权重（紧急任务更重要）
            time_weight = min(data1['time_window'], data2['time_window'])
            if time_weight < 0.5:
                time_weight = 6  # 增加非常紧急任务的权重
            elif time_weight < 1:
                time_weight = 3

            # 考虑任务距离和订单数量的权重
            task_dist_weight = min(data1['task_dist'], data2['task_dist']) / 10
            order_cnt_weight = (data1.get('order_cnt', 1) + data2.get('order_cnt', 1)) / 2

            # 考虑与仓库距离（远离仓库的点需要充电站支持）
            warehouse_dist_weight = (data1['dist_to_warehouse'] + data2['dist_to_warehouse']) / 20

            # 动态调整距离阈值，远离仓库的区域形成更大的社区
            max_dist = 10 * (time_weight + task_dist_weight) * (1 + warehouse_dist_weight / 20)

            if dist < max_dist:
                # 边权重综合考虑多种因素
                weight = (1 / (dist + 0.1)) * time_weight * (1 + task_dist_weight) * (1 + order_cnt_weight / 5) * (
                            1 + warehouse_dist_weight / 10)
                G.add_edge(node1, node2, weight=weight)

    # 使用Louvain算法进行社区检测，提高分辨率以形成更多社区
    communities = community_louvain.best_partition(G, resolution=1.2, random_state=42)

    # 为每个社区计算中心点和权重
    community_info = []
    for community_id in set(communities.values()):
        community_nodes = [node for node, cid in communities.items() if cid == community_id]
        points = [G.nodes[node]['pos'] for node in community_nodes]
        time_windows = [G.nodes[node]['time_window'] for node in community_nodes]
        task_dists = [G.nodes[node]['task_dist'] for node in community_nodes]
        deadlines = [G.nodes[node]['deadline'] for node in community_nodes]
        dist_to_warehouses = [G.nodes[node]['dist_to_warehouse'] for node in community_nodes]
        order_cnts = [G.nodes[node].get('order_cnt', 1) for node in community_nodes]

        # 计算加权中心点，考虑更多因素
        weights = []
        for tw, td, dw, oc in zip(time_windows, task_dists, dist_to_warehouses, order_cnts):
            # 紧急任务和远离仓库的区域权重更大
            time_weight = 3 / tw if tw < 0.5 else (2 / tw if tw < 1 else 1)
            dist_weight = td / 10
            warehouse_weight = dw / 10
            order_weight = oc / 2

            weights.append(time_weight * (1 + dist_weight) * (1 + warehouse_weight) * (1 + order_weight))

        total_weight = sum(weights) if sum(weights) > 0 else 1
        center_x = sum(p[0] * w for p, w in zip(points, weights)) / total_weight
        center_y = sum(p[1] * w for p, w in zip(points, weights)) / total_weight

        # 计算社区得分，考虑充电需求
        avg_time_window = sum(time_windows) / len(time_windows) if time_windows else 1
        avg_dist_to_warehouse = sum(dist_to_warehouses) / len(dist_to_warehouses) if dist_to_warehouses else 0
        urgency_score = sum(2 / tw for tw in time_windows if tw < 0.5)  # 紧急任务得分
        task_dist_score = sum(td / 10 for td in task_dists)  # 任务距离得分
        order_cnt_score = sum(oc for oc in order_cnts)  # 订单数量得分
        size = len(points)

        score = (
                size *
                (1 + urgency_score) *
                (1 + task_dist_score) *
                (1 / avg_time_window if avg_time_window < 0.5 else 1) *
                (1 + avg_dist_to_warehouse / 10) *  # 远离仓库的社区得分更高
                (1 + order_cnt_score / 10)  # 订单多的社区得分更高
        )

        # 计算社区到仓库的距离
        dist_to_warehouse = distance((center_x, center_y), warehouse)

        community_info.append({
            'id': community_id,
            'center': (float(center_x), float(center_y)),
            'size': size,
            'score': score,
            'dist_to_warehouse': dist_to_warehouse
        })

    # 按社区得分排序，选择得分最高的社区
    community_info.sort(key=lambda x: x['score'], reverse=True)

    # 如果社区数量小于需要的充电站数量，使用K-means补充
    if len(community_info) < num_stations:
        # 收集所有任务点，增加远离仓库的权重
        all_points = []
        point_weights = []

        for task in tasks:
            # 计算权重（远离仓库的点权重更高）
            sender_weight = distance(task.sender, warehouse) / 10
            receiver_weight = distance(task.receiver, warehouse) / 10
            time_weight_sender = 2 / ((task.dronetime - task.otime).total_seconds() / 3600) if (
                                                                                                           task.dronetime - task.otime).total_seconds() / 3600 < 1 else 1

            # 添加多个相同的点以增加权重（模拟加权K-means）
            weight_multiplier_sender = max(1, int(sender_weight * time_weight_sender * task.order_cnt))
            weight_multiplier_receiver = max(1, int(receiver_weight * time_weight_sender * task.order_cnt))

            for _ in range(weight_multiplier_sender):
                all_points.append([task.sender[0], task.sender[1]])
                point_weights.append(sender_weight * time_weight_sender * task.order_cnt)

            for _ in range(weight_multiplier_receiver):
                all_points.append([task.receiver[0], task.receiver[1]])
                point_weights.append(receiver_weight * time_weight_sender * task.order_cnt)

        # 转换为numpy数组
        X = np.array(all_points)

        # 确保至少有K-means所需的点数
        if len(X) < num_stations - len(community_info):
            # 如果点数不足，复制现有点
            X = np.repeat(X, (num_stations - len(community_info)) // len(X) + 1, axis=0)[
                :num_stations - len(community_info)]

        # 使用K-means补充充电站
        kmeans = KMeans(n_clusters=num_stations - len(community_info), random_state=42)
        kmeans.fit(X)

        # 添加K-means生成的充电站
        for i, center in enumerate(kmeans.cluster_centers_):
            dist_to_warehouse = distance((center[0], center[1]), warehouse)
            community_info.append({
                'id': len(community_info) + i,
                'center': (float(center[0]), float(center[1])),
                'size': 0,
                'score': dist_to_warehouse * 0.5,  # 根据到仓库距离给予基础分数
                'dist_to_warehouse': dist_to_warehouse
            })

    # 按社区得分排序，选择得分最高的前num_stations个社区
    community_info.sort(key=lambda x: x['score'], reverse=True)
    selected_communities = community_info[:num_stations]

    # 检查并调整充电站位置，确保与仓库之间有最小距离
    min_warehouse_distance = 1.0  # 最小距离（公里）
    charging_stations = []

    for community in selected_communities:
        center = community['center']
        dist_to_warehouse = distance(center, warehouse)

        # 如果太靠近仓库，向远离仓库的方向移动
        if dist_to_warehouse < min_warehouse_distance:
            # 计算方向向量（从仓库指向充电站）
            direction_x = center[0] - warehouse[0]
            direction_y = center[1] - warehouse[1]

            # 归一化方向向量
            dir_length = (direction_x ** 2 + direction_y ** 2) ** 0.5
            if dir_length > 0:
                direction_x /= dir_length
                direction_y /= dir_length
            else:
                # 如果方向向量为零（充电站与仓库重合），选择随机方向
                angle = random.uniform(0, 2 * math.pi)
                direction_x = math.cos(angle)
                direction_y = math.sin(angle)

            # 沿方向移动到达最小距离
            adjusted_x = warehouse[0] + direction_x * (min_warehouse_distance + 0.5)
            adjusted_y = warehouse[1] + direction_y * (min_warehouse_distance + 0.5)

            charging_stations.append((float(adjusted_x), float(adjusted_y)))
        else:
            charging_stations.append(center)

    # 如果充电站数量不足，添加更多充电站
    if len(charging_stations) < num_stations:
        # 在主要任务区域的边缘添加充电站
        task_points = [(t.sender[0], t.sender[1]) for t in tasks] + [(t.receiver[0], t.receiver[1]) for t in tasks]
        x_coords = [p[0] for p in task_points]
        y_coords = [p[1] for p in task_points]

        # 计算主要区域的边界
        min_x, max_x = min(x_coords), max(x_coords)
        min_y, max_y = min(y_coords), max(y_coords)

        # 在边界处添加充电站
        boundary_points = [
            (min_x, min_y), (max_x, min_y),
            (min_x, max_y), (max_x, max_y),
            ((min_x + max_x) / 2, min_y), ((min_x + max_x) / 2, max_y),
            (min_x, (min_y + max_y) / 2), (max_x, (min_y + max_y) / 2)
        ]

        # 按照到仓库的距离排序
        boundary_points.sort(key=lambda p: distance(p, warehouse), reverse=True)

        # 添加边界充电站，直到数量足够
        for point in boundary_points:
            if len(charging_stations) >= num_stations:
                break

            # 检查是否与现有充电站过近
            if all(distance(point, station) > 2.0 for station in charging_stations):
                charging_stations.append(point)

    # 确保不超过需要的数量
    return charging_stations[:num_stations]


def find_nearest_charging_station(pos: Tuple[float, float], charging_stations: List[Tuple[float, float]],
                                  warehouse: Tuple[float, float] = None) -> Tuple[Tuple[float, float], float]:
    """找到最近的充电站，如果充电站不足以提供所需电量，则考虑返回仓库"""
    if not charging_stations:
        if warehouse:
            return warehouse, distance(pos, warehouse)
        else:
            raise ValueError("没有可用的充电站")

    min_dist = float('inf')
    nearest_station = charging_stations[0]  # 默认使用第一个充电站

    for station in charging_stations:
        dist = distance(pos, station)
        if dist < min_dist:
            min_dist = dist
            nearest_station = station

    # 如果提供了仓库位置，并且返回仓库更近，则选择返回仓库
    if warehouse and distance(pos, warehouse) < min_dist * 1.2:  # 略微偏好充电站，乘以1.2
        return warehouse, distance(pos, warehouse)

    return nearest_station, min_dist


if __name__ == "__main__":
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

    # 计算充电站位置（传入仓库位置）
    charging_stations = calculate_charging_stations(tasks, warehouse, num_stations=6)
    print("\n充电站位置：")
    for i, station in enumerate(charging_stations, 1):
        print(f"充电站 {i}: ({station[0]:.6f}, {station[1]:.6f}), 距仓库: {distance(station, warehouse):.2f}km")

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
        for uav_idx, uav_tasks in enumerate(initial_solution):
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

        visualize_path(initial_solution, uavs, tasks, warehouse, charging_stations)
    else:
        print("\n没有可行路径，跳过路径可视化。")



