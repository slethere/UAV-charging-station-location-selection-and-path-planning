import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# 生成700条数据
np.random.seed(42)
num_records = 700

# 基础时间范围（2023-10-01 00:00:00 开始）
base_date = datetime(2023, 10, 1)

# 定义热点区域
# 热点区域1：矩形区域 (116.35, 39.85) 到 (116.40, 39.90)
# 热点区域2：圆形区域，中心 (116.25, 39.80)，半径 0.05 度
hotspots = [
    {"type": "rect", "x_range": (116.30, 116.45), "y_range": (39.80, 39.95)},  # 矩形热点
    {"type": "circle", "center": (116.20, 39.85), "radius": 0.08}  # 圆形热点
]

# 生成模拟数据
data = {
    "task_id": [],
    "otime": [],
    "dronetime": [],
    "sender_X": [],
    "sender_Y": [],
    "receiver_X": [],
    "receiver_Y": [],
    "order_cnt": []
}

current_time = base_date  # 初始化当前时间为基础时间

for i in range(num_records):
    # 随机选择热点区域
    hotspot = np.random.choice(hotspots)

    if hotspot["type"] == "rect":
        # 在矩形区域内随机生成点
        sender_X = np.random.uniform(hotspot["x_range"][0], hotspot["x_range"][1])
        sender_Y = np.random.uniform(hotspot["y_range"][0], hotspot["y_range"][1])
    elif hotspot["type"] == "circle":
        # 在圆形区域内随机生成点
        angle = np.random.uniform(0, 2 * np.pi)
        radius = np.random.uniform(0, hotspot["radius"])
        sender_X = hotspot["center"][0] + radius * np.cos(angle)
        sender_Y = hotspot["center"][1] + radius * np.sin(angle)

    # 非热点区域的点（少量）
    if np.random.rand() < 0.4:  # 20% 的点在非热点区域
        sender_X = np.random.uniform(116, 116.5)  # 非热点区域范围
        sender_Y = np.random.uniform(39.8, 40.3)

    # 接收点与发送点略有偏移
    receiver_X = sender_X + np.random.uniform(-0.08, 0.08)
    receiver_Y = sender_Y + np.random.uniform(-0.08, 0.08)

    # 时间字段
    # 根据时间段设置不同的时间间隔
    hour = current_time.hour
    if 8 <= hour < 10 or 11 <= hour < 14 or 17 <= hour < 20:  # 上午9-11点和下午3-5点，时间间隔更短
        time_interval = timedelta(minutes=np.random.randint(1, 10))
    else:  # 其他时间段，时间间隔更长
        time_interval = timedelta(minutes=np.random.randint(45, 60))

    otime = current_time
    current_time += time_interval  # 更新当前时间，确保下一个订单的时间更晚
    # dronetime 在 otime 的基础上增加一个随机的时间间隔（1到10分钟）
    dronetime_interval = timedelta(minutes=np.random.randint(1, 10))
    dronetime = (otime + dronetime_interval).strftime("%Y/%m/%d %H:%M:%S")

    # 订单数量
    order_cnt = np.random.choice([1, 2, 3, 4, 5], p=[0.4, 0.3, 0.15, 0.1, 0.05])

    # 添加到数据中
    data["task_id"].append(i + 1)
    data["otime"].append(otime.strftime("%Y/%m/%d %H:%M:%S"))
    data["dronetime"].append(dronetime)
    data["sender_X"].append(round(sender_X, 6))
    data["sender_Y"].append(round(sender_Y, 6))
    data["receiver_X"].append(round(receiver_X, 6))
    data["receiver_Y"].append(round(receiver_Y, 6))
    data["order_cnt"].append(order_cnt)

# 创建 DataFrame
df = pd.DataFrame(data)

# 按 otime 排序
df = df.sort_values(by="otime")

# 重置索引
df = df.reset_index(drop=True)

# 保存到 CSV 文件
df.to_csv("delivery_700_hotspots.csv", index=False)