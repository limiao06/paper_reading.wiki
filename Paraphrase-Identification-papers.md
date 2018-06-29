### 1. [SemEval-2015 Task 1: Paraphrase and Semantic Similarity in Twitter (PIT)](https://www.cis.upenn.edu/~ccb/publications/paraphrase-and-semantic-similarity-in-twitter.pdf)
一个评测的汇报论文，这里的任务是面向微博数据的。
* 首先介绍了数据是如何采集和产生的（没仔细看）
* 然后介绍了几个基线系统： Logistic Regression(使用n-gram overlapping feature)
* 介绍了比赛中排名靠前的系统：
* * ASOBEK: 使用了不同级别(word or char level n-gram)　的overlapping feature： union, intersection, size of t1 and t2; 然后使用SVM进行训练。 最优系统是 bi-char features(four overlapping features) + uni-word features (union and intersection), linear kernel
* * MITRE: 使用了多个模型，最后ensemble

### 2. [Baseline Needs More Love: On Simple Word-Embedding-Based Models and Associated Pooling Mechanisms](https://arxiv.org/pdf/1805.09843.pdf)
* 本文介绍了一中word embedding + pooling的baseline， 提出这个baseline 在很多NLP 任务上取得了很好的性能，并且提出一些任务（比如PI任务）对于词序并没有太大的需求。
* 本文的word embedding的使用方式有两种，一是finetune embedding, 而是在embedding后加入一层Linear， 然后finetune Linear层。
* 一些结论：
* * SWEB 对于长文本（100个词以上）的问题效果比较好， 而 LSTM CNN对于短文本效果比较好；
* * 对于情感分析这种任务，词序信息比较重要，LSTM CNN的效果会更好
* * 对于句子对比较任务， SWEB就很好了。

