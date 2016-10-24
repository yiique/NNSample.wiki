GRUUnits模块，包含3个类

## 2. ResetGate  
实现了重置门类  
### 1）attributes：  
`weight_xt`: t step用于x的权重  
`weight_htm1`: t－1 step用于hidden的权重  
`bias`: 偏置  
`weight_context`: 用于context的权重  
### 2）functions：  
`def __init__(self, wx_size, wh_size, bias_size=None, context=None)`   
`def apply(self, xt, htm1, activate_type='sigmoid')`   
