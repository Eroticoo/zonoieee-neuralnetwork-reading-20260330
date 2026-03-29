# 基于强化学习的非线性离散时间系统周期事件触发自适应跟踪控制设计

![论文抬头：标题与作者](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/tang-2022-periodic-event-triggered-adaptive-tracking-control-design/images/header.png)

- 关键词：周期事件触发机制；强化学习；神经网络；Actor-Critic；离散时间系统；自适应跟踪控制
- DOI / 论文链接：https://doi.org/10.1016/j.neunet.2022.06.039

## 1. 研究背景、问题定义与核心思路
### 1.1 研究动机与关键挑战

这篇论文聚焦的是一个在网络化控制里很现实的问题：离散时间非线性系统往往需要持续采样和持续更新控制器，但通信带宽、传感器能耗和在线计算资源并不是无限的。传统连续事件触发机制虽然能减少一部分不必要的更新，但仍然要求频繁监测误差条件，对资源紧张场景并不理想。

作者的切入点是把**周期触发**和**强化学习型最优控制**放到一起。周期触发负责减少连续监测带来的通信负担，actor-critic 结构负责在未知漂移动力学下近似长期性能指标和理想控制器，最终目标则是同时保证跟踪表现与闭环稳定性。论文真正想解决的，不只是“能不能少发数据”，而是“在少发数据的同时，系统是否还能稳定地实现长期跟踪控制”。

### 1.2 方法框架与核心思路

论文首先考虑如下离散时间非线性系统：



$$
\begin{aligned}
x(k+1) &= f(x(k)) + g(x(k))u(k),\\
y(k) &= Bx(k),
\end{aligned}
$$



其中 $x(k)\in\mathbb R^n$ 为状态，$u(k)\in\mathbb R^n$ 为控制输入，$y(k)$ 为输出，$f(\cdot)$ 是未知漂移项，$g(\cdot)$ 是已知光滑输入通道。围绕参考信号 $y_d(k)$，作者定义跟踪误差



$$
z(k)=x(k)-y_d(k),
$$



并把误差动力学写成



$$
z(k+1)=f(x(k))+g(x(k))u(k)-y_d(k+1).
$$



![系统模型：离散时间非线性系统与误差方程](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/tang-2022-periodic-event-triggered-adaptive-tracking-control-design/images/system_model.png)

在此基础上，作者设计了一个带周期特征的事件触发更新律。其结构核心可概括为



$$
k_{j+1}
=
k_j+\min_{i\ge 2}\left\{ i\iota \mid k_z G(k_j,i)>H(k_j)B(k_j)\right\},
$$



其中 $G(k_j,i)$ 描述相对误差，$B(k_j)=\|z(k_j)\|$ 反映当前跟踪误差强度，$k_z$ 为触发系数，$H(k_j)$ 是作者新引入的辅助变量，用来扩大阈值函数的作用范围。这个设计的关键思想是：控制器不是连续刷新，而是在周期检测条件下，仅当误差增长到足以触发阈值时才更新。

### 1.3 主要创新点

**创新点 1：** 提出带**周期特征**的事件触发机制，为离散时间非线性系统提供显式的最小触发间隔下界，从而减少连续监测造成的通信负担。

**创新点 2：** 在触发条件中引入辅助变量 $H(k_j)$，使得触发阈值可随误差状态调节，控制资源消耗与跟踪表现之间的平衡。

**创新点 3：** 用 critic RBFNN 近似长期性能指标，用 actor RBFNN 近似理想事件触发控制器，把 RL 结构真正嵌入事件触发控制设计。

**创新点 4：** 基于 Lyapunov difference 方法给出闭环系统 UUB 证明，并说明跟踪误差会收敛到零附近小邻域。

## 2. 核心方法与技术主线解析
### 2.1 整体技术路线

全文的方法链条可以概括为四步：

1. 从未知非线性离散时间系统出发，构造跟踪误差与理想控制输入关系。
2. 设计周期事件触发机制，用误差阈值而不是连续刷新来决定控制器何时更新。
3. 令 critic 网络近似长期性能指标 $R(k_j)$，令 actor 网络近似理想事件触发控制器。
4. 通过 Lyapunov difference 分析，把触发机制、神经网络更新律和误差系统统一到一个稳定性结论中。

这条路线说明，本文不是简单把 RL 当作黑箱求控制量，而是把**触发逻辑、长期性能和稳定性分析**三者绑在一起设计。

### 2.2 关键技术块解析

#### 技术块 A：系统模型把未知动力学、理想输入与误差系统连到一起

论文先从离散时间系统模型和误差方程出发，再定义理想输入 $u^\ast(e(k))$ 满足



$$
f(x(k))+g(x(k))u^\ast(e(k))-y_d(k+1)=0.
$$



于是实际误差系统可以理解为“实际控制输入与理想控制输入之间差距”驱动的动态系统。这一步的作用很基础，但非常关键，因为后面的 actor 近似对象并不是抽象控制律，而是这个理想输入。

![系统模型：离散时间非线性系统与误差方程](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/tang-2022-periodic-event-triggered-adaptive-tracking-control-design/images/system_model.png)

这块内容的价值在于，它把控制目标明确成“压缩误差系统”，而不是孤立地去拟合某个回报函数。对后文 RBFNN 近似和稳定性分析来说，这就是整个推导的起点。

#### 技术块 B：周期 ETM 用辅助变量调节触发频率

作者在 **3.1 Periodic event-triggering mechanism** 中给出本文最核心的触发条件。其逻辑并不复杂：只有当相对误差项 $G(k_j,i)$ 经触发系数放大后超过由 $H(k_j)B(k_j)$ 给出的阈值时，系统才进入下一个触发时刻。

![关键机制：周期事件触发条件](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/tang-2022-periodic-event-triggered-adaptive-tracking-control-design/images/periodic_etm.png)

这里最有价值的设计是辅助变量 $H(k_j)$。它并不是可有可无的修饰项，而是用来延展阈值函数范围、推迟下一次触发时刻的关键部件。也正因为有它，文中才能宣称触发间隔存在周期下界，通信事件数量可以随误差状态动态调节。这块机制属于全文的工程核心，因为没有它，所谓“节省通信资源”就无法落到一个可分析的触发律上。

#### 技术块 C：Figure 1 把 actor、critic、近似器和触发模块组织成闭环结构

论文没有把 critic 和 actor 分开孤立介绍，而是用 Figure 1 直接给出事件触发 RL 最优控制框图。系统输出先与参考信号形成误差，误差一方面送入 critic 估计长期性能指标，另一方面进入 approximator、触发条件和 actor 网络，最终由 controller 在触发时刻输出更新后的控制量。

![框架图：Figure 1，事件触发 RL 最优控制结构](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/tang-2022-periodic-event-triggered-adaptive-tracking-control-design/images/figure_1.png)

这张图的重要性在于，它清楚说明了本文并不是普通 actor-critic 外挂一个 ETM，而是让触发条件、辅助变量、critic 估值和 actor 控制器构成一个统一闭环。尤其是 `Auxiliary variable -> Triggering condition -> Controller` 这条链，解释了资源节约是如何直接嵌入控制回路的。

#### 技术块 D：Theorem 1 给出全文最终的稳定性结论

在所有设计落定后，作者在 **Theorem 1** 中给出总括性结论：对系统 (1)，在给定的事件触发律与网络权值更新律下，闭环系统全部信号均为 UUB，且跟踪误差 $z_1(k),z_2(k)$ 收敛到零附近小邻域。

![核心定理：Theorem 1，闭环 UUB 与误差收敛](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/tang-2022-periodic-event-triggered-adaptive-tracking-control-design/images/theorem_1.png)

这一定理的意义非常直接。它不是只证明触发机制本身不发散，也不是只说明网络权值有界，而是把**误差状态、触发控制器和 actor-critic 学习过程**一起纳入同一个稳定性命题。对这种资源受限控制设计来说，这一步就是方法可信度的真正支撑。

## 3. 仿真结果与对比分析
### 3.1 仿真设置与对比对象

论文给出两个验证场景。**Example 1** 是一个二维未知非线性离散时间系统，用来展示方法在一般模型上的跟踪、效用函数收敛和触发行为。该例中 RBFNN 采用 3 个节点，控制器和更新律参数在文中给出。**Example 2** 则使用扭摆系统，目的是说明该方法不是只适用于抽象数学例子，也能迁移到更接近物理系统的对象。

与很多机器学习论文不同，这篇文章没有设置多个外部 baseline 做横向比较，而是重点检查本文方案内部是否同时满足四件事：

- 状态是否能跟踪参考轨迹。
- 长期性能指标估计是否收敛。
- 触发间隔是否具有周期下界。
- 控制输入是否只在触发时刻更新且整体有界。

### 3.2 主要结果与对比说明

#### 证据块 A：Figure 2 说明 Example 1 中状态能稳定跟踪参考信号

![结果图：Figure 2，状态 $x_1$ 与期望轨迹](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/tang-2022-periodic-event-triggered-adaptive-tracking-control-design/images/figure_2.png)

Figure 2 展示了 Example 1 中 $x_1$ 对参考轨迹的跟踪结果。论文文字说明指出，系统状态在约 60 秒后即可较好贴合期望信号。这个结果至少支持一个稳妥结论：在未知离散时间非线性动力学下，本文控制方案能够完成基本跟踪任务，而不是只在理论推导里成立。

#### 证据块 B：Figure 5 表明 critic 估计的长期性能指标会收敛到零附近

![结果图：Figure 5，战略效用函数 $\hat R_1$](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/tang-2022-periodic-event-triggered-adaptive-tracking-control-design/images/figure_5.png)

Figure 5 关注的是估计战略效用函数 $\hat R_1$。作者的论点是，这个量包含未来跟踪表现的信息，而其快速收敛到零附近，意味着 critic 网络确实学到了可用于控制更新的长期性能评价。对 actor-critic 结构来说，这比单纯看状态轨迹更重要，因为它说明学习信号本身是稳定且有解释性的。

#### 证据块 C：Figure 13 直接体现了周期 ETM 的资源节约效果

![结果图：Figure 13，周期 ETM 下的触发间隔](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/tang-2022-periodic-event-triggered-adaptive-tracking-control-design/images/figure_13.png)

Figure 13 是本文最能体现“周期事件触发”价值的一张图。图中触发间隔 $K=k_{j+1}-k_j$ 始终保持在一个正的周期下界之上，没有出现连续密集触发。这个现象和作者在理论部分的主张是一致的：周期 ETM 不只是减少若干次通信，而是通过触发结构保证事件数量被限制在可控范围内。

#### 证据块 D：Figure 15 说明方法可以迁移到扭摆系统这类物理对象

![结果图：Figure 15，扭摆系统状态跟踪](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/tang-2022-periodic-event-triggered-adaptive-tracking-control-design/images/figure_15.png)

在 Example 2 中，Figure 15 展示了扭摆系统角度与角速度对参考信号的跟踪。论文指出，两类状态都能逐步贴近目标，误差收敛到小邻域。这个结果的价值在于，它把方法从抽象离散系统推进到了一个具有明确物理意义的装置模型，说明控制器结构本身具有一定迁移性。

#### 证据块 E：Figure 17 说明效用函数与控制输入在触发机制下保持可控

![结果图：Figure 17，战略效用函数与控制输入轨迹](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/tang-2022-periodic-event-triggered-adaptive-tracking-control-design/images/figure_17.png)

Figure 17 的两部分对应两个不同层面的结论。左图说明战略效用函数在 Example 2 中同样保持有界并收敛；右图则表明控制输入只在触发时刻发生更新，在区间 $[k_j,k_{j+1})$ 内保持不变。这正好回到了本文最初的目标：在不连续刷新控制器的情况下，仍然实现稳定的长期跟踪。

## 4. 后续研究方向
1. 标题：面向多输入多输出离散系统的周期触发 RL 控制扩展  
   *核心想法：把当前二维离散系统框架推广到更一般的 MIMO 非线性系统，并研究触发条件与多通道耦合误差之间的统一设计。*  
   数学推导难度：高  
2. 标题：带网络时延与丢包的周期事件触发最优控制  
   *核心想法：在现有 ETM 和 actor-critic 结构中显式引入随机时延、丢包和异步采样因素，分析资源受限网络控制下的稳定边界。*  
   数学推导难度：很高  
3. 标题：基于安全约束和输入饱和的事件触发强化学习控制  
   *核心想法：在周期 ETM 上进一步融合状态安全集、输入饱和和屏障型代价，使方法更接近真实执行器受限场景。*  
   数学推导难度：很高  

## 5. 总结与评价

这篇论文的价值，在于它把离散时间非线性系统中的**通信节约、长期最优控制和闭环稳定性**统一进同一个设计框架。系统模型给出误差动力学基础，周期 ETM 决定何时更新控制器，critic 近似长期性能，actor 近似理想控制律，Theorem 1 则把这些模块收束到一个 UUB 结论上。

从方法气质上看，这不是一篇追求复杂深度网络结构的论文，而是一篇非常典型的“控制设计驱动”论文。作者真正强调的是：在资源有限的离散系统里，触发逻辑本身必须可分析，神经网络更新必须服务于闭环目标，最终还要能用稳定性结论兜底。对后续做事件触发神经网络控制或 RL 控制的人来说，这篇文章提供的是一条很清晰的设计范式。
