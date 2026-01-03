# ALNS算法流程图

## 无人机配送路径优化的自适应大邻域搜索算法

```mermaid
flowchart TD
    A[开始] --> B[读取任务数据CSV文件]
    B --> C[计算仓库位置<br/>所有任务点的中心点]
    C --> D[使用Louvain社区检测<br/>计算充电站位置]
    D --> E[初始化无人机UAV对象<br/>设置速度、电池容量等参数]
    E --> F[生成初始解<br/>generate_initial_solution]
    
    F --> G[按时间排序任务]
    G --> H[前K个任务分配给K架无人机]
    H --> I[剩余任务分配给最近的无人机<br/>考虑电量和时间约束]
    I --> J[计算初始解总距离]
    
    J --> K[ALNS优化开始<br/>parallel_alns_optimize]
    
    K --> L[初始化ALNS参数]
    L --> M[定义破坏算子权重<br/>random_removal: 0.8<br/>worst_removal: 1.2<br/>related_removal: 1.0<br/>distance_based_removal: 1.8]
    M --> N[定义修复算子权重<br/>greedy_repair: 1.0<br/>regret_repair: 1.2<br/>distance_based_repair: 2.0]
    
    N --> O[设置模拟退火参数<br/>初始温度、冷却率]
    O --> P[迭代循环开始<br/>iteration < max_iterations]
    
    P --> Q{是否集中探索模式?<br/>no_improvement >= 8}
    Q -->|是| R[调整算子选择概率<br/>偏向距离优化算子]
    Q -->|否| S[按权重选择算子]
    
    R --> T[选择破坏算子]
    S --> T
    T --> U[选择修复算子]
    U --> V[计算移除任务数量<br/>8%-35%的任务]
    
    V --> W[应用破坏操作<br/>移除选定任务]
    
    W --> X{破坏算子类型}
    X -->|random_removal| Y[随机选择任务移除]
    X -->|worst_removal| Z[移除贡献最大距离的任务<br/>考虑位置权重和距离惩罚]
    X -->|related_removal| AA[移除地理位置相关的任务<br/>基于种子任务选择]
    X -->|distance_based_removal| BB[移除导致长距离的任务<br/>考虑路径偏离和任务密度]
    
    Y --> CC[生成破坏后的解]
    Z --> CC
    AA --> CC
    BB --> CC
    
    CC --> DD[应用修复操作<br/>重新插入移除的任务]
    
    DD --> EE{修复算子类型}
    EE -->|greedy_repair| FF[按最小增加成本插入<br/>尝试多个位置]
    EE -->|regret_repair| GG[基于遗憾值选择插入<br/>考虑多个无人机的差异]
    EE -->|distance_based_repair| HH[智能距离优化插入<br/>预筛选UAV和位置]
    
    FF --> II[生成多个候选解<br/>6-9个解]
    GG --> II
    HH --> II
    
    II --> JJ[并行评估候选解<br/>计算总距离]
    JJ --> KK[选择最佳候选解]
    
    KK --> LL{解的质量判断}
    LL -->|新最佳解| MM[更新最佳解和当前解<br/>score = 40]
    LL -->|更好解| NN[更新当前解<br/>score = 20]
    LL -->|接受较差解| OO[模拟退火接受<br/>score = 5]
    LL -->|拒绝| PP[保持当前解<br/>score = 0]
    
    MM --> QQ[重置无改进计数]
    NN --> RR[增加无改进计数]
    OO --> RR
    PP --> RR
    
    QQ --> SS[更新算子得分]
    RR --> SS
    SS --> TT{是否权重更新周期?<br/>iteration % 6 == 0}
    
    TT -->|是| UU[自适应调整算子权重<br/>基于历史得分]
    TT -->|否| VV[降低温度<br/>temperature *= 0.95]
    
    UU --> VV
    VV --> WW{终止条件检查}
    WW -->|连续30次无改进| XX[优化结束]
    WW -->|达到最大迭代次数| XX
    WW -->|否| P
    
    XX --> YY[输出最优解]
    YY --> ZZ[保存解到文件]
    ZZ --> AAA[计算详细执行信息<br/>充电次数、飞行时间等]
    AAA --> BBB[生成可视化地图<br/>显示路径和充电站]
    BBB --> CCC[结束]

    style A fill:#e1f5fe
    style K fill:#fff3e0
    style X fill:#f3e5f5
    style EE fill:#f3e5f5
    style LL fill:#e8f5e8
    style XX fill:#ffebee
    style CCC fill:#e1f5fe
```

## 关键组件说明

### 1. 破坏算子 (Destroy Operators)
- **随机移除 (Random Removal)**: 随机选择任务进行移除
- **最坏移除 (Worst Removal)**: 移除对总距离贡献最大的任务
- **相关移除 (Related Removal)**: 移除地理位置相近的相关任务
- **距离优化移除 (Distance-based Removal)**: 移除导致路径绕行的任务

### 2. 修复算子 (Repair Operators)
- **贪婪修复 (Greedy Repair)**: 按最小成本增加原则插入任务
- **遗憾修复 (Regret Repair)**: 基于多个选择间的遗憾值决策
- **距离优化修复 (Distance-based Repair)**: 智能选择插入位置优化总距离

### 3. 自适应机制
- **权重调整**: 根据算子历史表现动态调整选择权重
- **集中探索**: 连续无改进时切换到更激进的优化策略
- **模拟退火**: 早期有小概率接受较差解，避免局部最优

### 4. 约束处理
- **电池约束**: 考虑无人机电量限制和充电需求
- **时间约束**: 确保在任务截止时间前完成
- **负载约束**: 考虑载重对速度和耗电的影响
- **起降约束**: 包含垂直起降的时间和能耗

### 5. 并行优化
- **多候选解生成**: 每次迭代生成多个候选解
- **并行评估**: 使用多进程并行计算解的质量
- **进程池管理**: 高效利用多核CPU资源


