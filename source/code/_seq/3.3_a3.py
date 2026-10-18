model = nn.Sequential(
    nn.Linear(1, 1, bias=False),   # 组件一：一个神经元（没有激活函数时它就是乘一个数）
    nn.ReLU(),                     # 组件二：弯折
    nn.Linear(1, 1, bias=False), nn.ReLU(),
    nn.Linear(1, 1, bias=False),
)
