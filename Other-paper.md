## machine learning

### KDD2013 [Ad Click Prediction: a View from the Trenches](http://www.eecs.tufts.edu/%7Edsculley/papers/ad-click-prediction.pdf)

1. 介绍了一种分类算法： FTRL-Proximal， 可以看成是为logistic regression设计的一种优化的学习方法，可以使得学习到的模型有比较好的稀疏性。（仅仅在目标函数上引入l1 norm， 然后使用online sgd优化并不能取得比较好的稀疏模型）

2. 这是一篇来自google的文章， 考虑的问题是广告的点击率预测（CTR）问题， 因此数据量非常大， 文章给出了好多节省内存的工程方法， 整个文章既有理论（推导FTRL-Proximal的地方），又有很多工程技巧（各种节省空间的方法）。让人感叹google工程师好牛逼。