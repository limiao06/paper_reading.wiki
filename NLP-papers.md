## Sentence Embedding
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