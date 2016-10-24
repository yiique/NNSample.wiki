GRUUnits模块，包含3个类

## 1. GRUUnit  
GRU单元  

### 1）attributes：  
- `reset_gate`:  一个reset门，处理门计算，生成reset权重向量  
- `update_gate`:  一个update门，处理门计算，生成update权重向量  
- `weight_xt_candidate`: t step用于计算candidate的x的权重  
- `weight_htm1_candidate`: t step用于计算candidate的hidden t-1的权重  
- `hidden0`: 初始隐层  
- `bias`: candidate hidden的偏置  
- `weight_context`: 用于生成hidden层固定context的权重  
- `context`: candidate hidden层固定context  
- `weight_merge_out`: 用于merge out的权重
- `bias_merge_out`: 用于merge out的偏置

### 2）functions：  
- `def __init__(self, wx_size, wh_size, h_size, bias_size=None, context=None)`  
wx_size, wh_size, h_size, bias_size均为二元元组，context为1*di_hid的矩阵  
- `def apply(self, x_sequences, activate_type='tanh')`  
x_sequences为输入序列，（eg.一个vocab_size * emb_size的矩阵）, 输出所有的隐层结果，ndim=(n_step * 1 * di_hid)  
- `def merge_out(self, x_sequences, wm_size, activate_type='tanh')`  
x_sequences为输入序列，根据输入序列调用apply求得隐层，使用隐层，最近输入，[context]的concate结果，进行线性变换并输入，输出结果为矩阵（Note: 未做分类处理）  

## 2. ResetGate  
实现了重置门类  

### 1）attributes：  
- `weight_xt`:  t step用于x的权重  
- `weight_htm1`:  t step用于hidden t-1的权重  
- `bias`:  偏置  
- `weight_context`:  用于context的权重   

### 2）functions：  
- `def __init__(self, wx_size, wh_size, bias_size=None, context=None)`   
wx_size, wh_size均为2元元组, bias_size为2元元组（为None时默认不使用bias）, context为1*di_hid的矩阵（为None时默认无context）    
- `def apply(self, xt, htm1, activate_type='sigmoid')`   
xt, htm1均为向量，默认激活函数为sigmoid，返回一个1*di_hid的矩阵  

## 3. UpdateGate  
实现了更新门类

### 1）attributes：  
- `weight_xt`:  t step用于x的权重  
- `weight_htm1`:  t step用于hidden t-1的权重  
- `bias`:  偏置  
- `weight_context`:  用于context的权重   

### 2）functions：  
- `def __init__(self, wx_size, wh_size, bias_size=None, context=None)`   
wx_size, wh_size均为2元元组, bias_size为2元元组（为None时默认不使用bias）, context为1*di_hid的矩阵（为None时默认无context）    
- `def apply(self, xt, htm1, activate_type='sigmoid')`   
xt, htm1均为向量，默认激活函数为sigmoid，返回一个1*di_hid的矩阵  
