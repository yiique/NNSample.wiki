GRUUnits模块，包含3个类

## 2. ResetGate  
实现了重置门类  

### 1）attributes：  
- `weight_xt`:  t step用于x的权重  
- `weight_htm1`:  t－1 step用于hidden的权重  
- `bias`:  偏置  
- `weight_context`:  用于context的权重   

### 2）functions：  
- `def __init__(self, wx_size, wh_size, bias_size=None, context=None)`   
wx_size, wh_size均为2元元组, bias_size为2元元组（为None时默认不使用bias）, context为di_hid*1的矩阵（为None时默认无context）    
- `def apply(self, xt, htm1, activate_type='sigmoid')`   
xt, htm1均为向量，默认激活函数为sigmoid，返回一个1*di_hid的矩阵  

## 3. UpdateGate  
实现了更新门类

### 1）attributes：  
- `weight_xt`:  t step用于x的权重  
- `weight_htm1`:  t－1 step用于hidden的权重  
- `bias`:  偏置  
- `weight_context`:  用于context的权重   

### 2）functions：  
- `def __init__(self, wx_size, wh_size, bias_size=None, context=None)`   
wx_size, wh_size均为2元元组, bias_size为2元元组（为None时默认不使用bias）, context为di_hid*1的矩阵（为None时默认无context）    
- `def apply(self, xt, htm1, activate_type='sigmoid')`   
xt, htm1均为向量，默认激活函数为sigmoid，返回一个1*di_hid的矩阵  
