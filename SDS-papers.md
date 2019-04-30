## 2019.09 [Neural Approaches to Conversational AI](https://arxiv.org/pdf/1809.08267.pdf)
一篇综述性文章

### 第三章: QA and MRC
#### 3.1 知识库
通常由三元组组成，因此就构成了一个图，也叫做knowledge graph

#### 3.2 Semantic Parsing
（KB-QA state of the art的符号化方法） 将问题转换为语义表示形式，然后在知识图谱上进行查询。
问题：
* 1）如何将知识库中的实体、关系和自然语言句子中的实体、关系对应起来（考虑到自然语言的同义现象）
* 2）搜索复杂度较高： 特别是搜索复杂问题的queries时，存在多种可能的关系和路径，这个问题被成为MSR(multi-step reasoning)问题，3.4节中会介绍相关方法。

#### 3.3 Embedding-based 方法
* 这类方法只是解决KBC(Knowledge Base Completion)任务，即判断一个三元组是否可以被知识库推导出来
* 将知识库中的实体和关系都映射到向量空间，使用bilinear model来描述三元组的分数。

#### 3.4 Multi-Step Reasoning on KB 方法
* 符号化方法： The Path Ranking Algorithm (PRA) 需要的话可以看参考文献， 可能是使用某种方法，为relation r找到一些可能的关系路径？
* 神经网络方法： 有IRN， Neural LP等方法。 IRN由encoder, decoder, shared memory 和 controller组成。
* * encoder: 给定query (s,r,?), encoding 将s和r分别编码，然后拼接得到controller的初始状态s_o
* * Shared Memory: 有一组向量构成，每个向量表示一类关系或者实体，向量的相似关系表达了语义上概念的相似性
* * Controller： 一个类似attention RNN decoder的模块，不断访问Shared Memory
* * decoder: 在controller推理了一段时间后，使用controller的输出产生输出
* RL方法： 把MSR过程建模成为一个MDP （S, A, R, P） query q = (e_0,r,?) e_0表示初始节点 这里只是会把S用向量化的方式表示，这个推理过程会显式的在KB图中进行探索。
* * S: states， s_t 包含了t时刻之前所有到达过的节点， 选择过的action， 以及初始的query q， 这里的状态通常是向量化表示的，比如通过一个RNN
* * A: actions, 包含两类操作： 1）选择一个边，然后移动到下一个节点； 2）终止推理过程，使用当前节点作为答案返回
* * T: 转移矩阵， 这里是确定性的转移矩阵，对于某个节点，其所有的边以及选择每个边的奖励都是确定的
* * R: Rewards, 只有终止推理且答案正确奖励是1，其余都是0
* * Policy Networks: 策略由一个神经网络建模，使用REINFORCE方法进行训练， 为了解决奖励稀疏的问题（只有最终时刻有1）， 可以使用Monte Carlo Tree Search的方法来多选择有正面奖励的路径。

#### 3.5 Conversational KB-QA: 
属于面向任务的对话系统了， 这里提到了两个数据集 **SQA 和 CSQA**， 可以关注一下。

#### 3.6 Machine reading for Text-QA: 
本节主要介绍了阅读理解的一些数据集， 其中中文的有DuReader

#### 3.7 Neural MRC Models
目前的state-of-the-art的模型基本上都由以下几个部分构成
* Lexicon Embedding Layer: pretrained word embedding, 以及其他特征，比如字特征、 POS特征、 命名实体特征等， 有些还有匹配特征等
* Contextual Embedding Layer: ELMo or Bert
* Attention Layer: 通常是将query 信息通过attention 的方式引入到passage中， 得到所谓的question-aware representation Passage
* Reasoning: 有单步reasoning 和 多步 reasoning 两种

#### 3.8 Conversational Text-QA Agents
在MRC基础上的多轮扩展， 目前的数据集有 **CoQA**, **QuAC**等

### 第四章： 面向任务的对话系统
#### 4.1 概述

#### 4.2 评估和用户模拟

##### 4.2.1 评估指标
在对话系统领域，评估指标通常是以下评估指标的线性组合：
* 描述对话成功率的指标
* 描述对话效率的指标

##### 4.2.2 基于模拟的评估
基于模拟用户的评估。 
对模拟用户进行分类或者划分，这里介绍两个维度：
* 在粒度维度上， 模拟用户和系统是在 dialogue-act 层次还是在utterance 层次 进行交流
* 在方法维度上， 基于规则的，还是基于模型的

[微软对话挑战](https://github.com/xiul-msr/e2e_dialog_challenge)

##### 4.2.3 基于用户的评估
有两类用户：
* 一类是雇佣的用户，在给定的任务上进行测试，可以直接进行对话测试成功率等指标，也可以对比几个系统。这种测试方法比较昂贵，而且由于测试数目较少，可能结论不具有统计可信度。
* 另一类是真实的用户，有真实任务需求的用户，其评估结果更加可信，有一些Online/offline的评估技术，比如A/B-testing, conterfactual estimation？ 但是有一个风险是给用户体验会有负面的影响

##### 4.2.4 其他评估技术
提到一个self-play 技术（[Shah et al.2018](http://bingliu.me/papers/NAACL2018_bootstrapping-neural-conversational.pdf)）， 利用模拟用户和基于规则的对话系统，在dialog act层面生成对话，然后通过模板自动的将dialog act转化为自然语言，再利用crowed-sourcing，重写自然语言句子，使其自然度和多样性更好，以此来生成对话数据。 在次对话数据基础上，训练End-2-End的对话系统，然后再通过RL的方法，进行后续优化。 论文公布了两个[数据集](https://github.com/google-research-datasets/simulated-dialogue), 可以关注。

#### 4.3 NLU 和 DST

##### 4.3.1 NLU
* NLU 模块将user utterance作为输入，然后进行三个任务： 领域检测（domain detection）， 意图确定(intent determination) 和 slot tagging。 前两个任务是分类任务，而后一个任务是序列标注任务。 一般可以用biLSTM等网络来解决
* 有时，单独理解当前的utterance可能容易出现歧义性，或缺乏足够的信息，因此可以考虑利用过去的对话历史信息来帮助当前句子的理解。 本文介绍了两种方法： 
* * 1） [Hori et al. 2015](https://www.merl.com/publications/docs/TR2015-134.pdf): 利用LSTM编码所有的对话历史，（前一个句子的最终状态，作为当前句子的初始状态）， 为了区分用户和系统， 使用了两套不同参数的LSTM
* * 2) [Chen et al. 2016](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/06/IS16_ContextualSLU.pdf): 利用memory network 编码历史信息

此外，还可以使用multi-task learning的方式 jointly 解决上述三个问题， 或者是跨领域的学习， 以及如果做到 zero-shot learning， **可以参考文章中这部分的参考文献**。

##### 4.3.2 DST
这里涉及到对话状态的定义及跟踪方法。
* 有些人提出使用更加紧凑的binary表示方法， 
* [Mrksic et al. 2017](http://aclweb.org/anthology/P17-1163): 提出了一种Neural Belief Tracking方法， 可以解决slot value并没有直接出现在utterance中的情况，比如使用的同义词。
* [Ren et al. 2018](https://arxiv.org/pdf/1810.09587.pdf): 提出了一种新的状态跟踪算法， 模型的参数和slot-value的数目无关， 利用pretrained word vectors表示 语义词典， 在对话中的某个时刻，为每个slot 维护一个定长的向量表示， 然后跟slot的候选values 计算相似度
* [Lei et al. 2018](http://aclweb.org/anthology/P18-1133): 提出了一种利用text span来表示对话状态，进而进行DST及后续对话的方法。 论文中使用了两个数据集： [CamRest676](https://www.repository.cam.ac.uk/handle/1810/260970) (包含数据库，其中有110个餐馆， ) 和 [KVRET](https://nlp.stanford.edu/blog/a-new-multi-turn-multi-domain-task-oriented-dialogue-dataset/) **可以研究下这篇文章的评估方法！！！ 这篇文章有[代码实现](https://github.com/WING-NUS/sequicity) 值得精读**

#### 4.4 Dialogue Policy Learning
重点关注基于强化学习的策略优化

##### 4.4.1 Deep RL for Policy Optimization
* 模型： 结构、训练和推理：以DQN的结构为例，
* * DQN的输入的当前的对话状态，可以手工确定一些当前对话状态的特征，包括1）前一个用户操作涉及的dialog act，slot value的one-hot表示；2）前一个系统操作涉及的dialog act，slot value的one-hot表示；3）对话历史中涉及的slot-value的向量表示（基于DST模块的输出）4）当前的对话轮数；5）满足slot-value constraints的数据库项数目等。 
* * DQN的输出是一个向量，与系统的dialog act和slot相关。
* * DQN可以使用MLP建模， DQN就是利用深层神经网络来近似Q函数。
* * 可以使用DQN的训练方式进行训练（利用贝尔曼方程和experience replay）
* Warm-start Policy: 直接从零开始学习一个好的策略通常需要非常多的数据，为了加速训练过程，通常可以使用一个还不错的策略作为初始化策略。 如果有一批专家指导下生成的对话数据，可以使用有监督学习的方法得到一个初始策略；或者使用基于规则的系统生成一些对话数据，将这些数据填充到experience replay buffer中。
* 其他方法： 在次基础上，可以有很多改进方法，比如不是使用标准的MLP来模拟Q函数，而是利用Bayesian版本来更进行加有效的exploration，或者使用RNN建模对话历史，而不是使用专家设计的对话状态；
* * [(chen et al. 2018)](http://aclweb.org/anthology/C18-1107)使用graph neural networks对Q函数进行建模，图中的nodes与领域中的slot相关，也得到了不错的效果。 **这篇文章可以关注一下** ，利用开源工具包PyDial([论文](https://arxiv.org/pdf/1711.11023.pdf)， [代码](http://www.camdial.org/pydial/benchmarks/)), 可以进行对话策略的对比，该工具包集成了领域无关的对话模块、模拟用户、模拟识别错误等。
* * 也可以使用policy gradient的方法代替value function-based 方法。

##### 4.4.2 Efficient Exploration and Domain Extension
在强化学习中，通常面临exploitation和exploration的trade off，那么，如何更加有效的进行exploration呢？
* [Lipton et al. 2018](https://arxiv.org/pdf/1608.05081.pdf) 提出了一个BBQ network，与DQN非常类似，只是额外维护了网络参数W=(w1,w2,...,wd)的一个后延分布，假设每个w满足一个高斯分布，需要维护高斯分布的均值和方差，当选择action的时候，根据这一组高斯分布产生一个新的W'，然后选择在W'这个参数取值下，得分最高的action，就完成了exploration，相当于某个参数的方差越大，越可能在这个参数上进行exploration。具体更新高斯分布参数的方法可以参考论文，通过最小化变分自由能进行优化。
* 对于面向任务的对话系统，通常也需要不断的扩充intents和slots来扩展系统的功能，通常被成为domain extension，如何解决这个问题也是一个方向。如果domain entension和exploration结合起来，就更加复杂了。

##### 4.4.3 Composite-task dialogues
某个复杂任务由一组子任务构成，而且子任务之前还存在一些slot constraint，使得每个子任务不能独立的解决。**感兴趣可以参考下这部分的参考文献。**

##### 4.4.4 Multi-domain dialogues
也是涉及多个领域多个任务，与Composite-task dialogues的区别在于，多个任务之间是独立的。这里的重点在于如何可以学习到一个复用性比较强的策略，来处理各个领域（例如一些参数在多个领域之间可以共享）， **感兴趣可以关注这部分介绍的参考文献**

##### 4.4.5 Integration of Planning and Learning
最理想的通过强化学习的方法学习对话策略的方式是系统通过与真实用户(real user)的对话进行学习，但是这个成本太高了；
因此目前的方法是使用模拟用户与系统进行对话，但是模拟用户并不能真实的反映真实用户的行为；因此如何结合真实用户和模拟用户是一个研究方向。
这里提到了几种方法：
* Peng et al. 2018: 将训练过程分成了三个部分：1） direct RL：与真实用户交互中进行学习； 2）world model learning：根据1)中产生的数据优化模拟用户模型；3）planning：与模拟用户交互中学习
* Su et al. 2018b：将GAN的思路引进来，引入了一个discriminator来区分模拟用户和真实用户，当模拟用户产生的某个对话骗了discirminator时，才使用这个模拟对话进行RL学习

##### 4.4.6 Reward Function Learning
在强化学习的框架下，reward function非常重要，即使在真人对话中，要求用户在对话结束后提供明确的反馈也是不太方便的。这里提出了一些方法：
* Su et al. 2015: 通过标注数据，训练一个评估对话成功率的网络，根据这个网络的输出，作为reward
* Su et al. 2018a: 使用基于Guassian processes的active learning方式，在于真人的交互中同时学习reward function和policy
* Ultes et al. 2017ab: 指出对话成功只是描述对话策略的一个方面，提出了一些方法来平衡多种评估指标
* Liu and Lane 2018：利用GAN的思路，利用一个Discriminator来区分对话是由真人产生的还是策略产生的，将Discriminator的输出作为reward来优化对话策略。

#### 4.5 Natural Language Generation
传统的方法是基于规则或者模板的，这里也介绍了一些基于语料库的方法，感兴趣可以看一下。

#### 4.6 End-to-end Learning
在对话系统领域，传统的方法是分开优化各个模块，这样有好处，但是也有问题，这样构成的系统非常复杂，在某个模块上取得的提升在整体上带来的提升并不明显。因此，有学者考虑使用End-to-end learning的方法优化整个对话系统。通常，有两种构建end2end对话系统的方法：
* Supervised Learning:
* Reinforcement Learning:
本节介绍了几篇论文，感兴趣可以具体看一下。

#### 4.7 Further Remarks
* Beyond Slot-filling Dialogues: 面向任务的对话不仅限于slot-filling这种形式，有很多其他形式的对话，比如多模态的、谈判性质的、多玩家的等等；
* Weaker Learning Signals: 有时候可能不是那么容易获得label 或者 reward 信号，简单的比较信号（这个对话好于那个对话）可能更加容易且便宜获得。

### 第五章 Fully Data-Driven Conversation Models and Social Bots

#### 5.1 End-to-End Conversation Models
* LSTM model:
* HRED model: 据说LSTM model 在编码500个词以内的文本时是比较有效的， HRED可以编码更长的长下文信息
* Attention model: Attention model来源于nmt任务，也适合于nmt任务，但是在对话任务中，效果并不明显，因为输入句子中的某些词可能在输出中根本找不到对应的词。一些attention模型用于减少重复词的出现问题，因此在对话中有些作用。（这部分在5.2会重点讨论）
* Pointer-Network model: 在处理一些少见的专有名词时，会比较有用。

#### 5.2 挑战和解决方法
##### 5.2.1 回复的无意义性
* MMI 方法， 综合考虑P(T|S) 和 P(S|T) 生成T, 在原始的模型P(T|S)中，一些T与S无关的含有高概率（比如"我不知道"）会倾向被生成出来
* 类似GAN的方法：在对话中，人通常不太会生成无意义的回复，因此，D可以比较容易的学习出 “我不知道” 是不好的回复
* VHRED: 引入变分方法后，由于加入了带有随机性质的隐变量，可能可以减少无意义回复的生成
* 检索式的方法：检索式方法的回复集合是固定的，有些情况可能找不到合适的回复，但是在商用系统中，检索式的方法依然被大量使用

##### 5.2.2 说话人一致性问题
可能存在前后矛盾的情况，这是由于对话这个问题不是1对1, 而是1对多，甚至多对多 导致的。 1对多的训练样本之间本身就可能存在矛盾的问题，因此需要更加精细的模型建模问题。

* Li et al., 2016b: 将说话人信息用embedding的方式表示，建模到对话模型中
* Al-Rfou et al. 2016: 收集了包含说话人信息的大量对话数据，使用retrieval model建模这一问题，在选择回复R时，不只考虑输入I，还考虑说话人A，和对话历史C：p(R|I,A,C)；同时，通过一个辅助损失函数p(R|A)（描述用户是否会说这样的话），可以学到更好的speaker embedding 【待仔细看】
* Luan et al. 2017: 在对话数据上使用seq2seq模型，在非对话数据上使用autoencoder模型，使用multi-task的方式学习，共享两个模块的decoder参数。论文的出发点是：对话数据相比非对话数据是少的（类似机器翻译中的平行预料和非平行预料），对于特定用户的对话数据会更少，甚至某些用户可能没有对话数据，只有非对话数据（比如发出的Twitter post），本文可以在非对话数据上学习user embedding，通过共享解码器的方式，用到对话场景中。

* 【文中没有】，最近也有一些文章使用结构化或者半结构化的方式显示建模用户个性，像利用知识那样生成满足用户个性的对话。 例如论文（Personalizing Dialogue Agents: I have a dog, do you have pets too?）

##### 5.2.3 生成词重复问题
这个问题在机器翻译和对话中都存在，在对话中可能更加严重。
* Shao et al. 2017: 这篇论文的主要贡献有： 1. 在decoder中加入了解码器已生成内容的attention，和source attention 一起进行解码，这样希望可以避免生成重复的、矛盾的句子；2. 引入一种叫“target-glimpse model”的训练方式，在解码器端只解码定长的片段，这样可以一定程度避免内存溢出的问题，特别是target sentence很长时。3. “stochastic beam-search procedure with segment-by-segment reranking” 前面的随机beam search就是在beam search时，不是挑选概率最大的D个词，而是sample D个词出来，这样更容易产生多样性大一些的回复， segment-by-segment reranking有些类似MMI的意思，也是为了避免生成常见的评论。 target side attention一定程度减缓了重复生成词的问题。

* 【文中没有】在机器翻译中，一些论文提出了coverage的概念，利用source side的attention分数，减少某些部分被反复attend到的情况，进而减少重复生成的问题，在chatbot中，应该也有作用。

#### 5.3 Grounded Conversation Models
大多数的e2e的聊天模型都没有与对话中的真实环境发生关系，因此目前一个比较流行的方向是将环境信息也加入到对话中来，目前比较常见的办法也是在编码阶段，不只编码对话历史，还编码一些环境信息，比如：说话人、听话人的信息（5.2.2中的工作）、文本的知识(Ghazvininejad et al., 2018)、用户或者agent的视觉环境(Das et al., 2017a; Mostafazadeh et al., 2017)、用户的情感(Huber et al., 2018;Winata et al., 2017; Xu et al., 2018)等

* Visual Dialog(Das et al., 2017a)： 构建了一个visual dialog任务，基于一个给定的图片，进行一段一问一答的对话，任务是给定图片I，对话历史H，当前问题Qt, 给出回答。论文中对比了多种encoder: 1. Late Fusion (LF) Encoder: 将对话历史拼成一个长句子，用一个lstm编码； 2. HRE: 层次化的编码器，也可以引入attention； 3. Memory Net: 使用一个LSTM对各个H编码，然后放到memory中，然后使用Qt作为query计算memory的attention，得到context后，经过MLP得到编码结果

* * 实验结果发现： MN > HRE > LF。 MN好于HRE还是有些意外的，可能是这个任务上各个问题之间的关系不是很大， HRE+A的效果提升并不明显。

#### 5.4 Beyond Supervised Learning
在生成这种任务上，使用SL的方式有很多问题，比如训练测试过程不一致、优化目标不一致，特别在聊天任务上，评价目标都很难确定，引入RL是一个好的方法，但是这种方法的难点是如何定义reward。

* Li et al. 2016c: 使用强化学习的方式进行模型学习，有趣的是reward的定义方式

#### 5.5 Data

本章介绍了在e2e conversation model领域的数据集和数据特点，数据集包括：Twitter, Reddit, OpenSubtitles, Ubuntu, Persona-Chat等

#### 5.6 评估
* 在机器翻译和摘要领域，评估就是一个历史悠久的老问题，在chat领域，也没有例外。chat领域也是用了MT和summary领域的BLEU这类的指标进行评估，但是这些指标是否合适是很值得讨论的。

* BLEU sentence-level和corpus-level的区别是啥？这部分没看太懂

* 一些机器学习得到的指标也是不太可靠的。

#### 5.7 一些公开评测

可以看看。

### 第六章 工业对话机器人

#### 6.1 QA systems
关于QA的一些介绍，可以会看。
##### 6.1.1 Bing QA:
* 介绍了Bing QA的工作流程，首先检索，然后对文档进行排序，在排序较好的文档中，对段落进行排序，然后利用MRC算法从top段落中产生答案。
* 以及工业界上和学术界上SQuAD的区别，比如文档的规模和质量；响应时间；用户体验等。
* Bing QA 已经可以对话式的问题！ 在文章（Ren et al., 2018a）中，作者通过一些启发式的规则，从Bing的搜索log中发现了一些这样的数据，生成了一个包含（C,Q0,Q'）这样的数据集，C表示问答历史，Q0是需要上下文信息的问题，Q'是重写后的问题，可以使用这个问题单独检索。 然后利用seq2seq框架来完成这个任务。 【值得再看】

#### 6.2 任务导向的对话系统（虚拟助手）

* 本文介绍了工业界各个公司做的任务导向对话系统产品，和一些帮助构建对话系统的工具
* 可以看一下各个公司的工具
* 比如微软的多任务对话平台 TCP (Crook et al., 2016)

#### 6.3 Chatbots
* 介绍了一些商用的聊天系统，比如：
* 小冰，有相关的论文
* Replika, 有论文，有开源代码！！可以实现基于图片的对话，也可以产生特定用户的对话，参考说话人一致性的论文方法。
* Alexa Prize systems: [Ram et al., 2018](https://arxiv.org/pdf/1801.03604.pdf) 可以看一下这个论文，这篇文章介绍了在这个比赛中，各个队伍和平台方用到的有效的技术，包括NLU方面的（非常详细）、DM方面的、数据清洗方面的等等。 【值得回看】

### 第7章 结论和研究趋势

对整个论文的一些总结，以及未来重要方向的总结