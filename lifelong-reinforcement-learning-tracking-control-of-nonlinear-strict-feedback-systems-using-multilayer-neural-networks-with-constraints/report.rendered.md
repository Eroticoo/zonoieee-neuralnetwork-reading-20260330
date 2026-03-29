# 使用多层神经网络并带约束的非线性严格反馈系统终身强化学习跟踪控制

![论文抬头：标题与作者](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/lifelong-reinforcement-learning-tracking-control-of-nonlinear-strict-feedback-systems-using-multilayer-neural-networks-with-constraints/images/header.png)

- 关键词：严格反馈系统；多层神经网络；终身学习；Barrier Lyapunov函数；最优跟踪控制；Bellman误差
- DOI / 论文链接：https://doi.org/10.1016/j.neucom.2024.128139

## 1. 研究背景、问题定义与核心思路
### 1.1 研究动机与关键挑战

这篇论文讨论的是一个同时要求**最优性、安全性和持续学习能力**的控制问题。对象是未知动力学的非线性 strict-feedback 连续时间系统，任务是做轨迹跟踪，但状态和输入都受到约束，而且控制器还要能在多任务切换时避免 catastrophic forgetting。

作者指出，现有 ADP / actor-critic 最优控制方法大多只关注求解 HJB 方程，通常基于单层神经网络，且对约束和任务切换缺乏统一处理。另一方面，传统 barrier 方法可以做安全约束，但没有自然并入最优强化学习框架；终身学习方法可以缓解遗忘，但在在线控制里往往又缺少稳定性与安全性的闭环分析。本文想把这三件事放到同一套设计里。

### 1.2 方法框架与核心思路

论文考虑的严格反馈系统为



$$
\begin{aligned}
\dot x_1(t) &= f_1(x_1)+g_1(x_1)x_2,\\
\dot x_2(t) &= f_2(\bar x_2)+g_2(\bar x_2)u,
\end{aligned}
$$



其中 $\bar x_2=[x_1,x_2]^\top$，$u$ 为控制输入，$f_i(\cdot),g_i(\cdot)$ 为未知但 Lipschitz 连续的非线性函数。作者把参考跟踪误差定义为



$$
\zeta_1=x_1-r_d(t),\qquad \zeta_2=x_2-\alpha,
$$



并要求误差始终保持在时间变化的安全边界内。

![系统模型：strict-feedback 动态方程](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/lifelong-reinforcement-learning-tracking-control-of-nonlinear-strict-feedback-systems-using-multilayer-neural-networks-with-constraints/images/system_model.png)

为了同时处理安全和最优性，作者把时间变化 Barrier Lyapunov 函数并入强化学习代价：



$$
b(\zeta_i,\kappa_{e_i}(t))
=
\log\!\left(
\frac{\kappa_{e_i}^2}{\kappa_{e_i}^2-\zeta_i^2(t)}
\right),
$$



并在两步 backstepping 中分别构造带 barrier 项的最优性能指标。然后用多层神经网络近似 value function 和 control law，用 Bellman 误差驱动 critic 更新，用控制输入误差驱动 actor 更新，再在 critic 上加入 lifelong regularization 项，防止任务切换时遗忘旧任务。

### 1.3 主要创新点

**创新点 1：** 把 TVBLF 直接并入 IRL / ADP 的瞬时代价，使安全约束成为最优控制问题的一部分，而不是额外补丁。

**创新点 2：** 为 strict-feedback 系统构造两步 backstepping 的 actor-critic **多层神经网络**近似框架，并给出在线权值更新律。

**创新点 3：** 在 critic 更新中加入基于 Bellman 误差和 Fisher 信息的在线 lifelong learning 机制，用于缓解多任务切换时的 catastrophic forgetting。

**创新点 4：** 对闭环系统给出统一的稳定性、安全性与有界性分析，证明整体系统 UUB，并说明控制策略保持接近最优。

## 2. 核心方法与技术主线解析
### 2.1 整体技术路线

这篇论文的方法链条可以概括为：

1. 从 strict-feedback 系统出发，定义两层误差变量和时间变化安全边界。
2. 用 TVBLF 把安全约束转成代价爆炸结构，保证误差靠近边界时代价变得非常大。
3. 在两步 backstepping 中分别构造最优性能指标与 HJB 条件。
4. 用 actor-critic 多层神经网络逼近 value function 与 control law。
5. 用 Bellman 误差更新 critic，用控制输入误差更新 actor。
6. 在 critic 更新中加入 lifelong regularization，使新任务学习时保留旧任务的重要参数。

从控制视角看，这是把**安全约束、最优跟踪和持续学习**三种需求压进一个统一设计中的尝试。

### 2.2 关键技术块解析

#### 技术块 A：TVBLF 把安全约束转成可优化的代价结构

论文的第一块关键技术，是把时间变化 Barrier Lyapunov 函数写成



$$
b(\zeta_i,\kappa_{e_i}(t))
=
\log\!\left(
\frac{\kappa_{e_i}^2}{\kappa_{e_i}^2-\zeta_i^2(t)}
\right).
$$



![技术块：TVBLF 与第一步最优性能指标](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/lifelong-reinforcement-learning-tracking-control-of-nonlinear-strict-feedback-systems-using-multilayer-neural-networks-with-constraints/images/tvblf.png)

这个结构有两个关键表现：当误差靠近安全边界时，barrier 值会发散；当误差位于安全域内部并接近原点时，barrier 保持有限且可微。因此，作者可以把 barrier 项直接加进性能指标中，使“保持安全”转化为“避免高代价”。

这里 TVBLF 的角色属于**约束编码工具**。它不是单独的稳定性证明配角，而是后续 HJB、Bellman 误差和控制律推导的共同起点。没有这一块，后面的强化学习部分只能追求最优性，无法保证误差始终留在安全域内。

#### 技术块 B：Definition 1 与安全域定义给出 forward invariance 目标

作者进一步用安全集 $\mathcal S=\{\zeta_i\mid b(\zeta_i,\kappa_{e_i}(t))>0\}$ 来刻画允许的误差区域，并在 **Definition 1** 中把 forward invariance 明确为控制目标的一部分。

![技术块：Definition 1，安全集前向不变性](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/lifelong-reinforcement-learning-tracking-control-of-nonlinear-strict-feedback-systems-using-multilayer-neural-networks-with-constraints/images/definition_1.png)

这一定义的重要性在于，它把“误差不越界”从一句工程描述变成了一个可被 Proposition 2 精确引用的数学目标。后文关于 safety 的证明并不是泛泛地说系统有界，而是证明轨迹始终不会穿过安全集边界。

#### 技术块 C：Figure 1 展示了安全最优终身学习控制的整体结构

在进入权值更新细节前，作者先用框图说明整个控制器由 identifier、actor、critic 和 lifelong learning 模块协同构成。critic 负责近似 value function，actor 负责近似最优控制，identifier 负责未知动力学重构，而 lifelong term 只显式作用于 critic，但会通过 critic 进一步影响 actor。

![框架图：Figure 1，终身学习 OAT 控制结构](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/lifelong-reinforcement-learning-tracking-control-of-nonlinear-strict-feedback-systems-using-multilayer-neural-networks-with-constraints/images/figure_1.png)

这张图的作用属于**系统结构说明**。它把全文中分散的两步 backstepping、MNN 近似、Bellman 误差更新和 LL 正则项放到一条流程线上，帮助理解为什么本文不是“普通 actor-critic 上再加个正则项”，而是完整的闭环控制架构。

#### 技术块 D：Lemma 1 给出 actor-critic MNN 的误差驱动更新律

在神经网络训练部分，**Lemma 1** 给出了 critic 和 actor 多层网络的在线权值更新律。critic 由 Bellman 误差驱动，actor 由控制输入误差驱动，并都采用归一化梯度下降与附加稳定项。

![关键引理：Lemma 1，actor-critic MNN 更新律](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/lifelong-reinforcement-learning-tracking-control-of-nonlinear-strict-feedback-systems-using-multilayer-neural-networks-with-constraints/images/lemma_1.png)

这一步的核心意义在于：论文没有把控制问题简单交给黑箱 BP，而是显式推导了与闭环误差结构一致的更新律。也正因为如此，后面 Theorem 1 才能把网络权值、误差状态和 identifier 误差一起纳入统一的 Lyapunov 分析。

从 proof flow 看，Lemma 1 属于**算法可实现性与稳定性分析之间的桥**。没有这条引理，Theorem 1 无法对具体更新律给出 UUB 证明。

#### 技术块 E：Theorem 1 证明闭环系统在多任务学习下仍保持 UUB

本文最重的理论结果是 **Theorem 1**。它把系统动力学、误差方程、value function、identifier、actor 更新律和 LL-based critic 更新律同时纳入一个统一命题，并得出结论：整体闭环系统 UUB，且得到的控制策略接近最优且有界。

![核心定理：Theorem 1，闭环 UUB 与近最优性](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/lifelong-reinforcement-learning-tracking-control-of-nonlinear-strict-feedback-systems-using-multilayer-neural-networks-with-constraints/images/theorem_1.png)

这个定理的价值在于，它真正回答了“终身学习项会不会破坏闭环稳定性”这一关键问题。作者明确说明，LL 正则项会增加权值误差界，但不会破坏稳定性结论。这意味着 lifelong learning 在这里不是纯经验招数，而是经过闭环分析允许进入控制律设计的。

#### 技术块 F：Proposition 2 说明安全性来自 barrier 结构与 admissible policy 的共同作用

在稳定性之外，作者还通过 **Proposition 2** 专门证明安全性：若存在满足相应 HJB 条件的光滑函数，则闭环系统在控制输入作用下保持安全，同时最小化对应性能指标。

![安全命题：Proposition 2，forward invariance 与安全最优性](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/lifelong-reinforcement-learning-tracking-control-of-nonlinear-strict-feedback-systems-using-multilayer-neural-networks-with-constraints/images/proposition_2.png)

这条命题的角色很清楚。Theorem 1 管的是整体有界和近最优；Proposition 2 管的是**安全域不被穿破**。二者配合起来，才构成本文所宣称的 safe lifelong RL tracking control。

#### 技术块 G：Algorithm 1 把多任务切换与在线控制流程落成可执行算法

最后，**Algorithm 1** 给出完整流程：初始化 actor、critic 和 identifier；对每个任务，如果不是首个任务则先根据上一任务计算 Fisher 信息矩阵并进行 LL 调整；随后在每个时刻计算 tracking error、virtual control、Bellman error，更新三类网络，并显式执行 TVBLF 安全约束。

![算法流程：Algorithm 1，终身学习反馈控制流程](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/lifelong-reinforcement-learning-tracking-control-of-nonlinear-strict-feedback-systems-using-multilayer-neural-networks-with-constraints/images/algorithm_1.png)

这一步说明本文不是只给出静态分析结果，而是形成了可运行的 online control algorithm。尤其是“先用 Fisher 信息保留旧任务重要参数，再用当前 Bellman 误差学习新任务”这一逻辑，是全文区别于常规 actor-critic tracking control 的关键。

## 3. 仿真结果与对比分析
### 3.1 仿真设置与对比对象

实验对象是移动机器人轨迹跟踪，控制器同时考虑运动学与动力学。作者设置两个任务：Task 1 为直线轨迹，Task 2 为曲线路径，然后在 30 秒后重新回到 Task 1，用来测试多任务切换和任务回访场景。

比较对象主要是：

- **Prop LL**：本文提出的 safe lifelong MNN 方法。
- **Lit**：文献 [6] 的近期方法。

对比指标包括 Cartesian 轨迹误差、速度误差、控制输入、积分绝对误差 IAE、累计代价以及 actor-critic 权值在任务切换时的变化。

### 3.2 主要结果与对比说明

#### 证据块 A：Figure 2 表明本文方法在任务切换时仍保持更小的跟踪误差

![结果图：Figure 2，Cartesian 轨迹与位置误差](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/lifelong-reinforcement-learning-tracking-control-of-nonlinear-strict-feedback-systems-using-multilayer-neural-networks-with-constraints/images/figure_2.png)

Figure 2 展示了移动机器人在任务 1、任务 2、再回到任务 1 时的轨迹跟踪结果。作者指出，Prop LL 的位置误差在全程都保持较低，尤其在任务切换时明显优于文献方法。这个结果说明 lifelong regularization 的价值并不只是“保存旧权值”，而是切换任务时误差不会被突然放大。

#### 证据块 B：Figure 3 说明速度误差和控制输入同样更平稳

![结果图：Figure 3，速度误差与控制输入](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/lifelong-reinforcement-learning-tracking-control-of-nonlinear-strict-feedback-systems-using-multilayer-neural-networks-with-constraints/images/figure_3.png)

Figure 3 中，Prop LL 在速度误差上更平稳，控制努力也保持有界。作者特别强调，TVBLF 在任务初期能够快速把误差约束在预设边界内，而 LL 则在任务切换时帮助保留已有知识，因此不会像对比方法那样在切换点附近出现明显的误差放大。

#### 证据块 C：Figure 4 给出 IAE 与累计代价层面的综合优势

![结果图：Figure 4，IAE 与累计代价](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/lifelong-reinforcement-learning-tracking-control-of-nonlinear-strict-feedback-systems-using-multilayer-neural-networks-with-constraints/images/figure_4.png)

Figure 4 汇总了积分绝对误差和累计代价。作者给出的结论很明确：蓝色的 Prop LL 曲线整体低于红色的文献方法，尤其在任务切换和回访旧任务时优势更明显。这说明本文方法同时改善了瞬时跟踪质量和长期控制代价，而不是只在某个单一指标上占优。

#### 证据块 D：Figure 5 直接展示了 lifelong learning 对权值保持的作用

![结果图：Figure 5，多任务场景中的 actor-critic 权值范数](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/lifelong-reinforcement-learning-tracking-control-of-nonlinear-strict-feedback-systems-using-multilayer-neural-networks-with-constraints/images/figure_5.png)

Figure 5 观察的是 actor-critic 权值在任务切换时的变化。任务切换时确实会出现小幅尖峰，但由于任务 1 和任务 2 存在一定重叠，且 LL 项会把 critic 保持在旧任务的重要参数附近，所以回到 Task 1 后权值又靠近先前状态，没有出现严重漂移。这正是本文针对 catastrophic forgetting 所要解决的问题。

## 4. 后续研究方向
1. 标题：面向高维 strict-feedback 系统的多步 backstepping 终身学习控制  
   *核心想法：将当前两步 backstepping 推广到更一般的 n 步 strict-feedback 结构，并研究深层 MNN 在高维系统中的梯度稳定性。*  
   数学推导难度：很高  
2. 标题：将输入饱和与输出约束同时并入安全终身 RL  
   *核心想法：在 TVBLF 基础上进一步引入输入饱和和输出约束处理，使最优跟踪控制更接近真实机器人执行条件。*  
   数学推导难度：高  
3. 标题：基于任务相似度的自适应 Fisher 权重分配  
   *核心想法：根据任务之间的重叠程度动态调整 critic 正则强度，避免过强保留旧任务参数而压制新任务学习。*  
   数学推导难度：高  

## 5. 总结与评价

这篇论文的关键贡献，不是简单把 lifelong learning 叠加到 actor-critic 上，而是把**安全约束、最优跟踪、神经网络逼近和多任务记忆保持**放进同一个闭环控制框架中。TVBLF 负责把安全约束写进代价，Lemma 1 负责给出可分析的更新律，Theorem 1 负责整体 UUB，Proposition 2 则专门保证 forward invariance。

从神经网络控制的角度看，这篇文章很有代表性，因为它说明“在线持续学习”并不一定要以牺牲闭环分析为代价。只要 lifelong term 被正确嵌入 critic 更新结构，它仍然可以放在 Lyapunov 分析覆盖的范围内。这一点对后续做安全型、多任务型神经网络控制非常有参考价值。
