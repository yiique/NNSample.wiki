# Utils  

## 1. Params  

### 1) attributes  

- `_if_shared`：标识生成的参数是否是theano.shared类型，默认为True，设置False时返回numpy.array  

### 2) functions  

- `def __init__(self, if_shared=True)`  
- `def new(self, value)`  
value为list格式的参数值，返回floatX类型的参数
- `def constant(self, size, value=0)`  
size为二元元组，value为指定的常量值，返回floatX类型的参数  
- `def uniform(self, size, low=-1.0, high=1.0)`  
size为二元元组，low和high分别为最小／最大值，返回floatX类型的参数  