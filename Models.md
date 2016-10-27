# Models  

模型类，该类的所有输入和输出均为TensorType类型变量，不直接针对特定输入产生输出

## 1. DNNUnit  

### 1) attributes  

- `self._if_bias`：是否使用偏置，默认为True，在init函数中设定  
- `self._activate_type`：激活函数类型，默认为sigmoid，在init函数中设定  
- `self.weight`：权重  
- `self.bias`：偏置  

### 2) functions  

- `def __init__(self, input_size, output_size, if_bias=True, activate_type='sigmoid')`  
指定输入和输出的size，初始化参数  
- `def apply(self, unit_input)`  
输入为TensorType，经过计算后输出一个TensorType类输出  

## 2. Embedding  

### 1) attributes  

- `self.emb`：embedding矩阵  

### 2) functions  

- `def __init__(self, emb_size)`  
设定size，初始化一个embedding  
- `def apply(self, indexs)`  
输入imatrix类型的index，返回embedding值  

## 3. Pooling  

### 1) attributes  

-  `self.funcs`：字典类attribute，记录不同的pooling方法名和对应的内部函数

### 2) functions  

- `def __init__(self)`  
- `def apply(self, func_input, pooling_type='mean', axis=0)`  
输入TensorType类型的输入，输出池化结果，默认池化方法为mean，axis为0  
- `def _max(self, func_input, axis)`  
- `def _mean(self, func_input, axis)`  