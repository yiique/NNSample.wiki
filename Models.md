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

## 3. Gate  

### 1) attributes  

- `self._if_bias`：标识是否使用偏置  
- `self._context`：标识是否使用内容  
- `self._activate_type`：标识激活函数类型  
- `self.weight_xt`  
- `self.weight_htm1`  
- `self.bias`  
- `self.weight_context`  

### 2) functions  

- `def __init__(self, input_size, hidden_size, if_bias=True, context=None, activate_type='sigmoid')`  
input_size, hidden_size都是二元元组，context为一个tensor类型的变量  
- `def apply(self, xt, htm1)`  

## 4. GRUUnit  

### 1) attriubtes  

- `self._if_bias`：标识是否使用偏置  
- `self._context`：标识是否有context  
- `self._activate_type`：标识激活函数类型  
- `self.reset_gate`：GRU的重置门  
- `self.update_gate`：GRU的更新门  
- `self.weight_xt`  
- `self.weight_htm1`  
- `self.hidden0`：隐层初始值  
- `self.bias`  
- `self.weight_context`  
- `self.weight_merge_out`  
- `self.bias_merge_out`  

### 2) functions  

- `def __init__(self, input_size, hidden_size, if_bias=True, context=None, activate_type='tanh')`  
input_size, hidden_size均为二元元组  
- `def apply(self, sequences)`  
sequences为tensor3类型变量，每一维为一个step t的矩阵输入，函数返回一个tensor3类型的变量  
- `def merge_out(self, sequences, w_mo_size, merge_out_size)`  
sequences为tensor3类型变量，首先调用apply生成tensor3类型的hidden，然后和sequences以及context进行context，乘以权重，加上偏置后输出一个tensor3类型的变量  

## 5. Pooling  

### 1) attributes  

-  `self.funcs`：字典类attribute，记录不同的pooling方法名和对应的内部函数

### 2) functions  

- `def __init__(self)`  
- `def apply(self, func_input, pooling_type='mean', axis=0)`  
输入TensorType类型的输入，输出池化结果，默认池化方法为mean，axis为0  
- `def _max(self, func_input, axis)`  
- `def _mean(self, func_input, axis)`  