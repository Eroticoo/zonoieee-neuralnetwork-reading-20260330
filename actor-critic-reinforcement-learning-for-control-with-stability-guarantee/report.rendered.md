# 具有稳定性保证的控制用 Actor-Critic 强化学习

![论文抬头：标题与作者](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/actor-critic-reinforcement-learning-for-control-with-stability-guarantee/images/header.png)

- 关键词：强化学习；Lyapunov方法；稳定性保证；Actor-Critic；随机非线性系统；鲁棒控制
- DOI / 论文链接：https://doi.org/10.1109/LRA.2020.3011351

## 1. 研究背景、问题定义与核心思路
### 1.1 研究动机与关键挑战

这篇论文处理的是一个长期存在的矛盾：强化学习在复杂连续控制上表现很强，但学到的策略通常只通过回报来评价，很难给出闭环稳定性保证。对机器人控制来说，这个缺口并不只是理论遗憾，而是直接关系到安全性、可靠性和抗扰性。

作者的切入点非常明确。与其在模型未知的条件下直接套传统 Lyapunov 分析，不如先建立一个**可由采样数据验证的稳定性条件**，再把这个条件嵌进 actor-critic 框架内部，让 critic 不再只是“估值器”，而是带有稳定性语义的 Lyapunov critic。这样，学习过程就不再只是优化累计回报，而是同时满足稳定性约束。

### 1.2 方法框架与核心思路

论文把控制对象写成马尔可夫决策过程。状态、动作与状态转移满足



$$
s_t \in \mathcal S,\qquad a_t \in \mathcal A,\qquad s_{t+1}\sim P(\cdot\mid s_t,a_t).
$$



在稳定任务中，作者用一步后状态范数定义即时代价；在跟踪任务中，则用参考误差定义代价：



$$
c(s_t,a_t)=\mathbb E_{P(\cdot\mid s_t,a_t)}\|s_{t+1}\|,
$$



或



$$
c(s_t,a_t)=\mathbb E_{P(\cdot\mid s_t,a_t)}\|s^{(1)}_{t+1}-r\|.
$$



![问题定义：Definition 1，均值代价稳定性](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/actor-critic-reinforcement-learning-for-control-with-stability-guarantee/images/definition_1.png)

围绕这个代价，论文定义“均值代价稳定性”目标，即希望在某个吸引域内有



$$
\lim_{t\to\infty}\mathbb E\,c_\pi(s_t)=0.
$$



这一定义把稳定问题与 RL 中的代价最小化直接接上。接着，作者引入 Lyapunov 函数 $L:\mathcal S\to\mathbb R_+$，并不是去验证整个连续状态空间上的无穷多不等式，而是把稳定性条件改写成对采样分布 $\mu_\pi$ 的一个平均不等式。后续的 LAC 算法正是围绕这条条件做策略更新。

### 1.3 主要创新点

**创新点 1：** 提出面向随机非线性系统的**数据驱动稳定性定理**，把传统 Lyapunov 稳定性条件转化为可由采样分布验证的条件。

**创新点 2：** 构造 **Lyapunov critic**，并把它作为 actor-critic 中的 critic，使策略学习过程显式受到稳定性约束。

**创新点 3：** 给出 Lyapunov Actor-Critic (LAC) 算法，用拉格朗日乘子同时处理稳定性约束与最小熵约束。

**创新点 4：** 通过多种机器人控制任务和基因调控网络跟踪任务，展示稳定性约束在鲁棒性、抗扰动和泛化方面的实际收益。

## 2. 核心方法与技术主线解析
### 2.1 整体技术路线

本文的方法链条可以概括为四步：

1. 先定义一个与控制目标一致的代价函数，并据此定义“均值代价稳定性”。
2. 再在采样分布上建立 Lyapunov 不等式，得到稳定性定理。
3. 将满足该不等式的函数实现为 Lyapunov critic。
4. 在 actor 更新时，把 Lyapunov 下降条件作为约束加入目标函数，得到 LAC。

这条路线的关键，不是证明“某个已知控制器稳定”，而是让**稳定性条件本身变成学习目标的一部分**。

### 2.2 关键技术块解析

#### 技术块 A：Assumption 1 保证吸引域内状态可被采样到

作者先在 **Assumption 1** 中要求初始状态分布在感兴趣的吸引域内处处有正概率。这个假设看上去很弱，但它在证明链中是必要的，因为若吸引域内某些状态永远不会出现在采样数据里，就无法用数据验证 Lyapunov 条件。

![支撑条件：Assumption 1，吸引域可采样性](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/actor-critic-reinforcement-learning-for-control-with-stability-guarantee/images/assumption_1.png)

因此，这个假设的作用属于**模型可验证性条件**。它不直接给出控制律，但决定了后面的稳定性不等式能否从“理论存在”变成“数据可检验”。

#### 技术块 B：Theorem 1 给出数据驱动稳定性判据

本文最核心的结果是 **Theorem 1**。它表明：若存在一个正函数 $L(s)$ 和正常数 $\alpha_1,\alpha_2,\alpha_3$，使得



$$
\alpha_1 c_\pi(s)\le L(s)\le \alpha_2 c_\pi(s),
$$



并且在采样分布 $\mu_\pi$ 上满足



$$
\mathbb E_{s\sim\mu_\pi}\Bigl(\mathbb E_{s'\sim P_\pi}[L(s')-L(s)]\Bigr)
\le
-\alpha_3 \mathbb E_{s\sim\mu_\pi} c_\pi(s),
$$



则系统在均值代价意义下稳定。

![核心定理：Theorem 1，数据驱动稳定性条件](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/actor-critic-reinforcement-learning-for-control-with-stability-guarantee/images/theorem_1.png)

这个定理的价值在于，它把传统上需要在整个状态空间验证的 Lyapunov 下降条件，改写成只和采样分布有关的平均不等式。对强化学习来说，这意味着稳定性分析第一次被拉回到“经验数据可处理”的范围。

从证明流看，Theorem 1 是全文后续算法的理论支点。没有它，后面 LAC 中的 Lyapunov critic 只是一个带名字的函数逼近器；有了它，critic 的输出就具有明确的稳定性含义。

#### 技术块 C：Definition 1 把稳定目标改写成 RL 可优化的形式

虽然 **Definition 1** 出现在前面，但它在逻辑上是定理与算法之间的桥。作者不是直接用经典均方稳定性或跟踪误差稳定性表述问题，而是用“均值代价稳定性”统一稳定和跟踪任务。这样，控制理论中的稳定问题和 RL 中的 cost objective 被统一到了同一个符号体系里。

![桥接定义：Definition 1，均值代价稳定性](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/actor-critic-reinforcement-learning-for-control-with-stability-guarantee/images/definition_1.png)

这一块的作用属于**问题重述工具**。它让后面的 Lyapunov 判据与 actor-critic 更新都围绕同一个 $c_\pi(s)$ 展开，避免出现一套稳定性符号和一套 RL 符号各说各话的问题。

#### 技术块 D：Algorithm 1 把 Lyapunov critic 真正嵌入 actor-critic

在理论块落定后，作者给出 **Algorithm 1: Lyapunov-Based Actor-Critic (LAC)**。算法层面，它仍保留了 actor-critic 的基本结构：收集转移样本、更新 critic、更新 policy。但关键改动是 actor 的目标函数中加入了 Lyapunov 条件对应的约束项和熵约束项，并用拉格朗日乘子在线调节其权重。

![算法流程：Algorithm 1，Lyapunov-Based Actor-Critic](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/actor-critic-reinforcement-learning-for-control-with-stability-guarantee/images/algorithm_1.png)

这一块的意义主要有三点：

1. 它说明稳定性不是训练后再检验，而是训练时就参与优化。
2. 它把 Lyapunov critic 从“分析量”变成“训练信号”。
3. 它保留了最大熵 actor-critic 的探索能力，因此稳定约束并没有把 RL 退回到保守的确定性设计。

工程上看，LAC 是把 control-theoretic prior 植入 model-free RL 的一个很干净的方式。它不要求系统模型已知，也不要求显式求解最优控制问题，而是通过 Lyapunov 约束引导策略梯度朝稳定方向走。

## 3. 仿真结果与对比分析
### 3.1 仿真设置与对比对象

实验覆盖 CartPole、HalfCheetah、FetchReach、Swimmer、Minitaur 以及两类基因调控网络跟踪任务。主要比较对象是：

- **LAC**：本文方法。
- **SAC**：软 actor-critic，作为强 baseline。
- **SPPO**：Lyapunov 约束版本的 PPO 变体。
- **LQR**：在部分稳定任务中作为模型驱动基线。

论文主要从五个角度评价：收敛性、任务性能、闭环稳定性、对参数不确定性与扰动的鲁棒性、以及对新参考轨迹的泛化能力。

### 3.2 主要结果与对比说明

#### 证据块 A：Figure 1 说明 LAC 的训练收敛更稳

![结果图：Figure 1，累计控制代价比较](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/actor-critic-reinforcement-learning-for-control-with-stability-guarantee/images/figure_1.png)

Figure 1 汇总了多个任务的训练累计代价。最稳定的结论是：LAC 在所有实验中都能稳定收敛，而 SAC 和 SPPO 在某些任务上会停在次优解甚至不收敛。对控制问题来说，这个结果很关键，因为它说明稳定性约束并没有牺牲可学性，反而提高了训练的一致性。

#### 证据块 B：Figure 2 直接展示了稳定性保证带来的状态收敛差异

![结果图：Figure 2，GRN / CompGRN 状态轨迹](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/actor-critic-reinforcement-learning-for-control-with-stability-guarantee/images/figure_2.png)

Figure 2 是最直接的稳定性证据。在 GRN 和 CompGRN 任务中，LAC 训练出的策略能让所有状态轨迹收敛到参考信号；相比之下，SAC 会出现发散或围绕参考信号持续振荡的情况。这个对比支持了本文最重要的主张：Lyapunov 约束不是只改善数值指标，而是会改变闭环系统的实际动态性质。

#### 证据块 C：Figure 3 与 Figure 4 显示 LAC 对参数变化和外扰更稳

![结果图：Figure 3，参数不确定性鲁棒性](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/actor-critic-reinforcement-learning-for-control-with-stability-guarantee/images/figure_3.png)

Figure 3 考察系统参数变化与过程噪声。作者在 CartPole 中改变杆长，在 GRN 中改变生物参数并引入过程噪声。结论是，LAC 在这些变化下仍能保持较高跟踪精度，而 SAC 在训练环境外的参数设置上明显失效。

![结果图：Figure 4，持续扰动下的性能](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/actor-critic-reinforcement-learning-for-control-with-stability-guarantee/images/figure_4.png)

Figure 4 则考察外部扰动。论文统计了不同扰动幅值下的死亡率或累计代价。总体趋势很清楚：LAC 在 CartPole、GRN、Swimmer、Minitaur 等更脆弱的系统上显著优于 SAC 和 SPPO，在很多场景下也优于 LQR。这说明稳定性约束带来的不是表面上的“保守稳定”，而是更强的抗扰能力。

#### 证据块 D：Figure 5 说明 LAC 学到的是可泛化跟踪策略

![结果图：Figure 5，未见参考轨迹上的泛化](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/actor-critic-reinforcement-learning-for-control-with-stability-guarantee/images/figure_5.png)

Figure 5 测试了对未见参考信号的跟踪能力。LAC 能较稳定地跟踪不同周期的正弦参考和不同常值参考，而且方差较小；SAC 对原训练参考还能工作，但换到新参考信号后容易退化。这个结果很重要，因为它表明 LAC 的稳定性结构并未把策略限制在“记忆训练分布”的窄域内。

#### 证据块 E：Figure 6 揭示了 Lyapunov 候选选择会影响鲁棒性

![结果图：Figure 6，不同 Lyapunov 候选的影响](https://cdn.jsdelivr.net/gh/Eroticoo/zonoieee-neuralnetwork-reading-20260330@a273cb9e029a91f834e231dca796ba6f1457ad59/actor-critic-reinforcement-learning-for-control-with-stability-guarantee/images/figure_6.png)

作者还比较了有限时域累计代价与无限时域 value function 两类 Lyapunov 候选。Figure 6 表明，这些选择对收敛速度影响不大，但会显著影响扰动下的鲁棒性。尤其是在 CartPole 中，较短时域的 Lyapunov 候选反而能带来更强的抗冲击能力。这说明“Lyapunov critic 长什么样”本身也是一个设计自由度，而不是只要有一个 critic 就够了。

## 4. 后续研究方向
1. 标题：面向约束 MDP 的 Lyapunov Actor-Critic 扩展  
   *核心想法：在当前稳定性约束之外，再把状态约束和输入约束显式写进策略更新，形成真正的 safe RL 控制框架。*  
   数学推导难度：高  
2. 标题：多 Lyapunov 候选的自适应切换机制  
   *核心想法：针对不同任务阶段在线切换有限时域和无限时域 Lyapunov critic，兼顾收敛速度与抗扰鲁棒性。*  
   数学推导难度：很高  
3. 标题：面向部分可观测系统的稳定性 critic 学习  
   *核心想法：将当前完全状态可见的 LAC 推广到带观测器或记忆状态的 POMDP 场景，研究观测误差下的稳定性判据。*  
   数学推导难度：很高  

## 5. 总结与评价

这篇论文最有价值的地方，在于它没有把“稳定性保证”停留在 RL 外围的事后分析，而是把 Lyapunov 条件直接内化进 actor-critic 的训练目标。于是，critic 不再只是回报估计器，而成为带有控制理论意义的 Lyapunov critic。

从技术结构看，Definition 1 统一了稳定与跟踪任务，Assumption 1 保证吸引域可由数据覆盖，Theorem 1 给出可采样验证的稳定性判据，Algorithm 1 则把这个判据落成 LAC。实验部分进一步说明，这种稳定性结构不仅提高了收敛一致性，还明显改善了鲁棒性和泛化能力。

如果把它放在神经网络控制与强化学习控制的发展线上看，这篇文章提供的是一个非常清晰的范式：**先把控制目标重写成可学习的稳定性条件，再让神经网络 actor-critic 去逼近满足该条件的策略**。这比单纯追求高回报更接近真正可部署的控制系统设计。
