# 面向敏捷飞行的 Actor-Critic 模型预测控制：可微优化与强化学习的结合

![论文抬头：标题与作者](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/actor-critic-model-predictive-control-differentiable-optimization-meets-reinforcement-learning-for-agile-flight/images/header.png)

- 关键词：Actor-Critic；模型预测控制；可微优化；四旋翼敏捷飞行；神经网络代价图；Model-Predictive Value Expansion

## 1. 研究背景、问题定义与核心思路
### 1.1 研究动机与关键挑战

这篇论文针对的是敏捷四旋翼飞行中的一个核心矛盾：**模型预测控制**擅长利用动力学和约束做短期优化，部署时也更稳健；**强化学习**则更适合直接从任务奖励中学复杂行为，尤其适合无人机竞速这类高机动任务。但两者各有明显短板。纯 MPC 往往依赖精细的任务代价设计和人工调参；纯 model-free RL 虽然能学到很激进的策略，却容易在分布外场景、动力学变化和真实部署时变得脆弱。

作者想解决的问题很明确：能不能把 RL 的任务级学习能力和 MPC 的结构先验真正合并，而不是松散地把 MPC 当成外部黑箱？论文给出的回答是把**可微分 MPC 直接嵌到 actor 网络的最后一层**，让网络去学习 MPC 的代价参数，而不是直接输出控制量。

### 1.2 方法框架与核心思路

论文从一般离散时间动力学出发：



$$
x_{k+1}=f(x_k,u_k),\qquad x_k\in\mathcal X,\quad u_k\in\mathcal U.
$$



控制目标被写成带动力学和输入约束的优化问题：



$$
\pi(x)=\arg\min_{u} J(x)
\quad
\text{s.t.}\quad
x_0=x,\;
x_{k+1}=f(x_k,u_k),\;
u_k\in\mathcal U.
$$



在 MPC 侧，作者进一步把代价统一成可实时求解的二次规划形式：



$$
J_{\mathrm{QP}}(x)=
\sum_{k=0}^{N}
\begin{bmatrix}
x_k\\
u_k
\end{bmatrix}^{\!\top}
Q_k
\begin{bmatrix}
x_k\\
u_k
\end{bmatrix}
+
p_k
\begin{bmatrix}
x_k\\
u_k
\end{bmatrix}.
$$



本文的核心想法，是不再手工设计这组 $Q_k,p_k$，而是让前端神经网络从观测 $s_k$ 中输出这些代价项，再把它们送进可微分 MPC。于是 actor 不再直接给出控制，而是输出



$$
u_k \sim \mathcal N\!\Bigl(
\mathrm{diffMPC}(x_k,Q(s_k),p(s_k)),\Sigma
\Bigr),
$$



其中均值由可微 MPC 给出，方差由 PPO 负责探索调节。这样一来，强化学习负责“学会什么样的代价能完成任务”，MPC 负责“在当前动力学和约束下把这个代价转成可执行控制”。

### 1.3 主要创新点

**创新点 1：** 将可微分 MPC 嵌入 actor-critic 结构内部，形成 AC-MPC，而不是把 MPC 作为外部黑箱控制器调用。

**创新点 2：** 提出 **neural cost map**，用神经网络直接学习二次代价中的 $Q_k$ 和 $p_k$，避免为不同飞行任务手工设计复杂成本函数。

**创新点 3：** 提出 **Model-Predictive Value Expansion (MPVE)**，利用 MPC 预测轨迹改进 critic 的训练目标，从而提升样本效率。

**创新点 4：** 通过 critic Hessian 与学习到的 MPC 代价项之间的相关性分析，给出 AC-MPC 内部机理的可解释性证据。

## 2. 核心方法与技术主线解析
### 2.1 整体技术路线

本文的方法主线可以概括为：

1. 用一般动力学约束和二次规划代价统一表示控制问题。
2. 让 actor 前端网络输出神经代价图 $Q(s_k),p(s_k)$。
3. 在 actor 末端接入可微分 MPC，利用模型和约束求得控制均值。
4. 用 PPO 更新神经代价图参数，用 critic 学习长期价值。
5. 进一步利用 MPC 预测轨迹构造 MPVE，增强 critic 训练。
6. 最后通过 critic 曲率与学习到的终端代价之间的相关性分析解释 AC-MPC 的内部工作机理。

这意味着 AC-MPC 的核心并不是“用 RL 调一下 MPC 参数”，而是把**代价学习、预测控制和价值学习**组织成了一条端到端可微分链路。

### 2.2 关键技术块解析

#### 技术块 A：Figure 1 给出 AC-MPC 与传统 AC-MLP 的结构差异

Figure 1 是理解全文最重要的一张图。图中上半部分是标准 AC-MLP：actor 直接由多层感知机输出动作；下半部分是本文提出的 AC-MPC：actor 先输出 cost map，再交给 diffMPC 结合状态和约束求解动作。

![框架图：Figure 1，AC-MPC 与 AC-MLP 对比](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/actor-critic-model-predictive-control-differentiable-optimization-meets-reinforcement-learning-for-agile-flight/images/figure_1.png)

这张图的价值在于，它直接解释了作者想要的结构先验来自哪里。AC-MPC 的控制命令不是任意网络输出，而是由一个带动力学和约束的优化层生成，因此它天然保留了模型驱动控制对可行性和短期预测的偏好。这也是后文鲁棒性和分布外表现更强的直观来源。

#### 技术块 B：Algorithm 1 把 PPO、神经代价图和 diffMPC 串成训练闭环

在 **Algorithm 1** 中，作者给出了 AC-MPC 的标准训练流程。每次迭代先按



$$
u_k \sim \mathcal N\!\Bigl(
\mathrm{diffMPC}(x_k,Q(s_k),p(s_k)),\Sigma
\Bigr)
$$



收集轨迹，再计算 reward-to-go 和 advantage，随后通过 PPO 风格的策略梯度以及 diffMPC 的反向传播更新 cost map，同时拟合 value function。

![算法流程：Algorithm 1，AC-MPC 训练流程](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/actor-critic-model-predictive-control-differentiable-optimization-meets-reinforcement-learning-for-agile-flight/images/algorithm_1.png)

这一块的关键不只是“能训练”，而是说明了**MPC 优化层本身参与了策略梯度传播**。也就是说，网络学习的不是最终动作，而是能让优化器在当前动力学下输出好动作的代价系数。这比直接输出动作更贴近控制设计逻辑。

#### 技术块 C：Algorithm 2 用 MPVE 把 MPC 的预测轨迹转化为 critic 训练信号

作者没有把 MPC 在时域内预测出来的后续状态和动作丢掉，而是进一步提出 **Model-Predictive Value Expansion**。在 **Algorithm 2** 中，MPC 预测得到的 $x_{k:k+H},u_{k:k+H}$ 被用于构造更丰富的 value targets，再配合 TD$(\lambda)$ 更新 critic。

![算法流程：Algorithm 2，带 MPVE 的 AC-MPC](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/actor-critic-model-predictive-control-differentiable-optimization-meets-reinforcement-learning-for-agile-flight/images/algorithm_2.png)

这一块的意义很大，因为它体现了 AC-MPC 不只是在 actor 侧使用模型。MPVE 说明模型预测还能反哺 critic，让价值网络在较少真实交互样本下获得更强的尾部成本信息。后面的样本效率实验正是围绕这一点展开。

#### 技术块 D：Figure 10 揭示 critic 学到的曲率信息与 MPC 代价项高度相关

在文章后半部分，作者进一步研究 AC-MPC 内部到底学到了什么。Figure 10 通过线性 probe 去预测学习到的终端二次代价 $Q_N,p_N$，输入则来自 critic 值函数的 Hessian 和梯度信息。

![技术分析图：Figure 10，critic 曲率与 learned cost 的相关性](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/actor-critic-model-predictive-control-differentiable-optimization-meets-reinforcement-learning-for-agile-flight/images/figure_10.png)

作者观察到，线性层已经能较准确地从 critic 的导数信息恢复出 learned cost terms。这说明 critic 学到的并不只是一个模糊回报估计器，而是与 MPC 使用的局部二次代价地形存在强相关。这块分析虽然不是收敛性定理，但它为 AC-MPC 的内部耦合提供了很有说服力的机理解释。

## 3. 仿真结果与对比分析
### 3.1 仿真设置与对比对象

实验围绕四旋翼敏捷飞行与竞速任务展开，包含 Horizontal、Vertical、SplitS 等不同难度赛道，以及悬停稳定化任务。主要比较对象包括：

- **AC-MPC**：本文方法，actor 末端为可微分 MPC。
- **AC-MLP**：标准 PPO 风格 actor-critic，多层感知机直接输出动作。
- **Tracking MPC**：基于参考轨迹的传统 MPC。
- **L1-MPC**：带自适应结构的强模型驱动基线。

评价指标覆盖训练奖励、成功率、平均速度、抗风扰表现、对初始条件变化的泛化、对动力学参数变化的鲁棒性，以及 MPVE 对样本效率的提升。

### 3.2 主要结果与对比说明

#### 证据块 A：Figure 5 说明 AC-MPC 在困难赛道上训练更快、上限更高

![结果图：Figure 5，不同赛道上的奖励演化](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/actor-critic-model-predictive-control-differentiable-optimization-meets-reinforcement-learning-for-agile-flight/images/figure_5.png)

Figure 5 比较了 AC-MLP 与 AC-MPC 在三条赛道上的训练奖励。作者给出的结论很清楚：在较简单的 Horizontal 赛道，两者表现接近；但在 Vertical 和 SplitS 这类更依赖复杂机动的任务上，AC-MPC 收敛更快，最终奖励也更高。这说明把模型和约束放进 actor 结构后，策略搜索空间被收缩到更有意义的区域，从而改善了样本效率。

#### 证据块 B：Figure 6 展示 AC-MPC 在风扰和初值变化下更稳健

![结果图：Figure 6，风扰与初始条件变化下的基线比较](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/actor-critic-model-predictive-control-differentiable-optimization-meets-reinforcement-learning-for-agile-flight/images/figure_6.png)

Figure 6 的 A 面板考察垂直赛道中的强风扰，B 面板考察水平赛道中的初始位置变化。论文正文进一步指出，在 Vertical Wind 条件下，AC-MPC 的成功率和平均速度分别达到 **83.33%** 与 **10.76 m/s**，明显优于 L1-MPC 的 **41.66%** 与 **8.69 m/s**，而 AC-MLP 和普通 MPC 在该设置下无法稳定完成任务。这个证据支持一个非常稳妥的结论：把 MPC 结构先验嵌入 actor 后，系统对外扰和状态偏移的耐受性显著提升。

#### 证据块 C：Figure 7 说明 AC-MPC 对动力学参数变化更不敏感

![结果图：Figure 7，质量、惯量和角速度上限变化下的成功率](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/actor-critic-model-predictive-control-differentiable-optimization-meets-reinforcement-learning-for-agile-flight/images/figure_7.png)

Figure 7 进一步考察质量、XY 惯量和机体角速度上限的变化。图中 AC-MPC 在大范围参数偏移下仍保持较高成功率，而 AC-MLP 的性能随着参数偏离标称值会更快下降。这个现象与方法结构是一致的，因为 AC-MPC 在部署时仍然显式使用动力学模型，因此在一定范围内可以通过修改模型参数来适应变化，而无需完全重新训练。

#### 证据块 D：Figure 8 表明 MPVE 对低 $\lambda$ 区域的样本效率提升尤其明显

![结果图：Figure 8，MPVE 对样本效率的影响](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/actor-critic-model-predictive-control-differentiable-optimization-meets-reinforcement-learning-for-agile-flight/images/figure_8.png)

Figure 8 针对悬停稳定任务比较了 AC-MLP、AC-MPC 与 AC-MPC(MPVE) 在不同 TD$(\lambda)$ 设置下的最终奖励。图中的趋势很明显：MPVE 在较低 $\lambda$ 区域提升最大，这与作者的解释一致，即低 $\lambda$ 时 critic 对短期 Bellman 目标依赖更强，因此 MPC 预测带来的额外尾部信息更有价值。这个结果证明 MPVE 不是装饰性扩展，而是对 critic 学习真正有贡献的模块。

## 4. 后续研究方向
1. 标题：面向状态约束与安全飞行包线的 AC-MPC 扩展  
   *核心想法：在当前输入约束基础上进一步纳入显式状态约束、碰撞约束和安全屏障函数，使 AC-MPC 可直接面向安全关键飞行任务。*  
   数学推导难度：很高  
2. 标题：面向动力学不确定性的自适应可微 MPC 学习框架  
   *核心想法：把在线模型辨识或不确定性传播并入 diffMPC，使 actor 既学习代价，也能对模型失配进行显式补偿。*  
   数学推导难度：很高  
3. 标题：AC-MPC 的稳定性与收敛性理论分析  
   *核心想法：在经验结果之外，进一步建立可微 MPC 嵌入 actor-critic 后的闭环稳定性、策略改进和 critic 曲率一致性的理论保证。*  
   数学推导难度：很高  

## 5. 总结与评价

这篇论文最重要的贡献，是把强化学习和模型预测控制的结合，从“外部拼接”推进到了“结构级融合”。神经网络不再直接输出动作，而是输出代价；可微 MPC 不再只是求解器，而是 actor 的最后一层；critic 不再只是价值估计器，还通过 MPVE 和曲率分析与 MPC 代价形成了可解释联系。

从实验上看，AC-MPC 的优势并不是只体现在某一条曲线上，而是同时体现在困难任务上的训练效率、分布外扰动下的成功率、动力学变化下的泛化，以及 MPVE 带来的 critic 学习增强。对神经网络控制和强化学习控制研究来说，这篇文章提供了一个很清晰的方向：如果能把优化结构、动力学先验和价值学习真正组织到同一条可微链路里，RL 在真实控制任务中的可部署性会明显提升。
