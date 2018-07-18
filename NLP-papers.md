## Sentence Embedding

### 2017.05 [Supervised Learning of Universal Sentence Representations from Natural Language Inference Data](https://arxiv.org/pdf/1705.02364.pdf)
介绍及提出了一些句子的编码方式，包括：
1. 普通的LSTM、GRU、 Bi-LSTM-last(concate last fw and bw state)
2. Bi-LSTM + max/mean pooling （可能是本文首先提出的？）
3. self-attention ([Lin et al.,2017](https://arxiv.org/pdf/1703.03130.pdf)): 将LSTM得到的hidden state 经过一层变换作为key, query是待训练参数，使用乘性attention机制，进行self attention， 这里可以使用多个query（企图获取不同的句子信息），最终得到不同的context 然后concat起来。
4. Hierarchical ConvNet: 借鉴了AdaSent([Zhao et al.,2015](https://arxiv.org/pdf/1504.05070.pdf))的想法，使用多层CNN，每层通过max pooling得到各层的句向量表示然后concat 起来。

实验发现， Bi-LSTM + max pooling 效果最好。 （embedding是4096维，很高）


### 2017.09 [DiSAN: Directional Self-Attention Network for RNN/CNN-Free Language Understanding](https://arxiv.org/pdf/1709.04696.pdf)
1. 该论文描述了一种基于attention的句子编码方式， 可以看成是LSTM或CNN的替代品，用于有监督学习中对句子进行编码。
2. 训练速度上会比LSTM有较大优势
3. 具体模型： 
首先提出了multi-dimention attention机制，也就是attention score不再只是一个数字，而是一个向量，在每一维上使用attention机制加权求和;
然后提出了token2token self attention （将一个序列处理为一个序列），和 source2token self attention （将一个序列处理为一个向量）;
又提出了Directional Self-Attention， 引入了forward attenion和 backward attention;
最终模型为 forward t2t Self-Attention concate backward t2t self-attention + s2t self attetion, 将一个句子（序列）处理为一个向量
4. 实验结果看这个方法比LSTM、CNN等模型的性能好一些。

Codes: [Github](https://github.com/taoshen58/DiSAN)

### 2018.01 [Universal Language Model Fine-tuning for Text Classification](https://arxiv.org/pdf/1801.06146.pdf)
* ULMFiT: 提出了一种基于语言模型的预训练方法，得到句子的向量表示用于句子分类问题

#### 分为三步：
1. 在一个大的集合上预训练一个general 的LM
2. 在特定任务上进行LM finetune
3. finetune classifer

#### 一些细节
* general LM: [AWD-LSTM](https://arxiv.org/pdf/1708.02182.pdf) embedding size=400, 3层， 1150 hidden activations per layer, BPTT batch size=70, dropout: linear layers:0.4, RNN layers: 0.3, input embedding layers: 0.4, embedding layers: 0.05, weight dropout for RNN hidden-to-hidden: 0.5; Adam:beta_1=0.7(not 0.9); batch size=64, base lr=0.004 for finetune LM, base lr=0.01 for finetune classifier.

* LSTM LM中的一些细节, [代码](https://github.com/fastai/fastai/blob/master/fastai/lm_rnn.py):
1. embedding layer droput: EmbeddingDropout（0.05 or 0.1）: 对于一个input batch， 随机选择一些词， 把这个batch中所有句子的这些词都设为0， 使得经过为embedding后，这些词的embedding 向量是0向量
2. input layer dropout: LockedDropout (0.4): 经过embedding后， 对 seq_len*batch_size*embedding_size这个矩阵进行dropout， 之所以叫Lock，是在时序维度进行了固定， 即只生成了一个dropout矩阵（batch_size*embedding_size），然后在时间维度上重复seq_len份，作为最终的dropout mask， 这中方式对于处理RNN这类的时序输入比较有效[Gal & Ghahramani(2016)](https://arxiv.org/pdf/1512.05287.pdf)。
3. RNN layers dropout: LockdedDropout(0.3): 在多层RNN之间， 前一层的output 经过dropout 作为后一层的输入， dropout 也使用上述 LockedDropout的方式
4. weight dropout for RNN hidden2hidden: WeightDrop(0.5): 是将LSTM（或者各种RNN变种中） 与h_{t-1}有关的参数矩阵的参数进行dropout, 以防止recurrent连接可能导致的overfitting， 与LockedDropout类似，在不同时刻的dropout值保持一致。
5. softmax 层和 encoder的embedding 层 参数共享。

* LM finetune： 
1. Discriminative fine-tuning: 不同层使用不同的学习率， 经验方法： 首先只finetune最高层，找到一个比较好的学习率，然后下面每一层的学习率是上一层的1/2.6。 从高到底，学习率递减。 这里使用的优化方法是SGD？
2. Slanted triangular learning rates: 这里认为固定学习率或者学习率递减都不是好办法， 这里提出了一个三角形的学习率变化曲线，先线性增加学习率，再线性降低学习率，希望可以使参数快速到达一个合理的区域，然后在细微调整参数。 具体公式见论文， 经验设置为cut_frac=0.1, ratio=32, and η_max=0.01
* Target task classifier finetune
1. 网络结构： concat pooling([h_T, maxpool(H), meanpool(H)]) + 2 linear blocks (batch normalization + dropout + ReLU) + output layer + softmax
2. Gradual unfreezing: 直接finetune 所有层，有可能造成catastrophic forgetting， 训练方法是先unfreeze 最后一层进行训练， 然后解冻下一层进行训练，直到解冻所有层。 有些类似[chain-thaw](https://arxiv.org/pdf/1708.00524.pdf), 区别是并不是每次只训练一层，而是每次加入一层进行训练
3. BPTT for Text Classification: 这部分得看下具体实现代码，没有完全理解
4. Bidirectional language model: 这里训练了forward 和backward 两个LM， 每个LM训练不同的classifier， 然后两个classifier ensemble 预测。




### 2018.02 [Deep contextualized word representations](https://arxiv.org/pdf/1802.05365.pdf)
* ELMo: 一种新的得到 word embedding的方法， 通过句子的上下文得到某个词的embedding，所以说是contextualized。
* 本文是NAACL-HLT 2018的best paper.
* Higher-level 的LSTM states可以捕获上下文相关的词义信息（例如可以用于做word sense disambiguation tasks），而low-level的LSTM states可以捕获句法（syntax）层次的信息，比如可以做POS任务

#### 结构
1. BiLM:  多层双向语言模型，最高层用于预测下一个时刻的word，前向语言模型和后向语言模型共享word embedding层和softmax output层
2. ELMo： L层双向语言模型对于某个位置的词，可以产生2L+1个向量表示，包括word_embedding 和 每层两个方向的LSTM states, ELMo使用task specific linear combination来生成这个位置的词向量表示， 其中参数包含权重向量和缩放因子
3. 如何在有监督任务中使用： 两种方式，一是和word embedding concat 以后使用， 而是在输出层和 ht concat 后使用， 经验表明，加入中等强度的dropout和l2 norm会有帮助
4. 双向语言模型结构： 1）2层的BiLSTM (4096 units，两层间使用residual连接) 然后 linear project to 512 dim,), 2) 2048 character n-gram convolutional filters + 2个high way层， 然后linear project to 512 dim。


[Codes](https://allennlp.org/elmo): 

### 2018.03 [Universal Sentence Encoder](https://arxiv.org/pdf/1803.11175.pdf)
论文介绍了两种sentence embedding方法， 主要用于迁移学习。

#### 两种方法为：
1. [Transformer](https://arxiv.org/pdf/1706.03762.pdf): 基于"Attention is all you need"论文，使用self-attention的方式对输入句子进行编码，编码得到的各个位置（词）的向量相加得到句子的句向量
2. [Deep Averaging Network (DAN)](http://www.anthology.aclweb.org/P/P15/P15-1162.pdf): 将句子中的所有词和bigram的embedding相加， 然后通过DNN得到最终句子的向量表示

#### 训练方法为：
1. 基于无监督的方法，即[skip-thought](http://papers.nips.cc/paper/5950-skip-thought-vectors.pdf)（在一段文本中，使用某个句子预测前一个句子和后一个句子）
2. 基于conversation system的方法
3. 基于一些分类任务

#### 一些结论：
1. Transformer的结果总体上略好于DAN，但是DAN也很不错，由于DAN的计算复杂度较低，在综合考虑计算能力和性能时也很有优势
2. 基于句子的transfer learning性能要好于基于word的transfer learning， 二者一同使用性能会更好
3. transfer learning 在数据量较少时效果比较明显，数据很多的化就不太明显了

## Misc
### 2018.04 [ETH-DS3Lab at SemEval-2018 Task 7: Effectively Combining Recurrent and Convolutional Neural Networks for Relation Classification and Extraction](https://arxiv.org/pdf/1804.02042.pdf)
该论文描述了“SemEval-2018 Task 7”的冠军系统， 有非常详细的各种优化方式，包括数据集的处理、数据扩充、超参数调整、使用upsample和weighted cross entropy处理imbalance数据等方法，工作非常扎实，有很好的参考意义。
下面是一些有用的结论：
1. 至少在该任务上，upsampling和weighted cross entropy对处理imbalance数据比较有效
2. 单层的CNN和双向LSTM的效果就很不错，不比更复杂的模型差， LSTM处理长句子性能更好些，CNN处理短句子效果更好些，本文使用了根据句子长度调整CNN 和 RNN weight的融合方式