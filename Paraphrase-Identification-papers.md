### 1. [SemEval-2015 Task 1: Paraphrase and Semantic Similarity in Twitter (PIT)](https://www.cis.upenn.edu/~ccb/publications/paraphrase-and-semantic-similarity-in-twitter.pdf)
一个评测的汇报论文，这里的任务是面向微博数据的。
* 首先介绍了数据是如何采集和产生的（没仔细看）
* 然后介绍了几个基线系统： Logistic Regression(使用n-gram overlapping feature)
* 介绍了比赛中排名靠前的系统：
* * ASOBEK: 使用了不同级别(word or char level n-gram)　的overlapping feature： union, intersection, size of t1 and t2; 然后使用SVM进行训练。 最优系统是 bi-char features(four overlapping features) + uni-word features (union and intersection), linear kernel
* * MITRE: 使用了多个模型，最后ensemble

### 2. [Baseline Needs More Love: On Simple Word-Embedding-Based Models and Associated Pooling Mechanisms](https://arxiv.org/pdf/1805.09843.pdf)


