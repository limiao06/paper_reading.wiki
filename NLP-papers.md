### ETH-DS3Lab at SemEval-2018 Task 7: Effectively Combining Recurrent and Convolutional Neural Networks for Relation Classification and Extraction (https://arxiv.org/pdf/1804.02042.pdf)
该论文描述了“SemEval-2018 Task 7”的冠军系统， 有非常详细的各种优化方式，包括数据集的处理、数据扩充、超参数调整、使用upsample和weighted cross entropy处理imbalance数据等方法，工作非常扎实，有很好的参考意义。
下面是一些有用的结论：
1. 至少在该任务上，upsampling和weighted cross entropy对处理imbalance数据比较有效
2. 单层的CNN和双向LSTM的效果就很不错，不比更复杂的模型差， LSTM处理长句子性能更好些，CNN处理短句子效果更好些，本文使用了根据句子长度调整CNN 和 RNN weight的融合方式