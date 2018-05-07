## Sentence Embedding

### [Supervised Learning of Universal Sentence Representations from Natural Language Inference Data](https://arxiv.org/pdf/1705.02364.pdf)
介绍及提出了一些句子的编码方式，包括：
1. 普通的LSTM、GRU、 Bi-LSTM-last(concate last fw and bw state)
2. Bi-LSTM + max/mean pooling （可能是本文首先提出的？）
3. self-attention ([Lin et al.,2017](https://arxiv.org/pdf/1703.03130.pdf)): 将LSTM得到的hidden state 经过一层变换作为key, query是待训练参数，使用乘性attention机制，进行self attention， 这里可以使用多个query（企图获取不同的句子信息），最终得到不同的context 然后concat起来。
4. Hierarchical ConvNet: 借鉴了AdaSent([Zhao et al.,2015](https://arxiv.org/pdf/1504.05070.pdf))的想法，使用多层CNN，每层通过max pooling得到各层的句向量表示然后concat 起来。

实验发现， Bi-LSTM + max pooling 效果最好。 （embedding是4096维，很高）


### [DiSAN: Directional Self-Attention Network for RNN/CNN-Free Language Understanding](https://arxiv.org/pdf/1709.04696.pdf)
1. 该论文描述了一种基于attention的句子编码方式， 可以看成是LSTM或CNN的替代品，用于有监督学习中对句子进行编码。
2. 训练速度上会比LSTM有较大优势
3. 具体模型： 
首先提出了multi-dimention attention机制，也就是attention score不再只是一个数字，而是一个向量，在每一维上使用attention机制加权求和;
然后提出了token2token self attention （将一个序列处理为一个序列），和 source2token self attention （将一个序列处理为一个向量）;
又提出了Directional Self-Attention， 引入了forward attenion和 backward attention;
最终模型为 forward t2t Self-Attention concate backward t2t self-attention + s2t self attetion, 将一个句子（序列）处理为一个向量
4. 实验结果看这个方法比LSTM、CNN等模型的性能好一些。


Codes: [Github](https://github.com/taoshen58/DiSAN)

## Misc
### [ETH-DS3Lab at SemEval-2018 Task 7: Effectively Combining Recurrent and Convolutional Neural Networks for Relation Classification and Extraction](https://arxiv.org/pdf/1804.02042.pdf)
该论文描述了“SemEval-2018 Task 7”的冠军系统， 有非常详细的各种优化方式，包括数据集的处理、数据扩充、超参数调整、使用upsample和weighted cross entropy处理imbalance数据等方法，工作非常扎实，有很好的参考意义。
下面是一些有用的结论：
1. 至少在该任务上，upsampling和weighted cross entropy对处理imbalance数据比较有效
2. 单层的CNN和双向LSTM的效果就很不错，不比更复杂的模型差， LSTM处理长句子性能更好些，CNN处理短句子效果更好些，本文使用了根据句子长度调整CNN 和 RNN weight的融合方式