# 六层框架的最小代码映射（每层挑一个代表性动作）
class AIProduct:
    def __init__(self):
        self.llm = ModelLayer()          # ① 模型层：选型、路由、降级
        self.kb  = DataLayer()           # ② 数据层：知识库、清洗、权限
        self.flow = Orchestrator()       # ③ 编排层：RAG / 工作流 / Agent
        self.ui  = ExperienceLayer()     # ④ 体验层：交互、引用、反馈按钮
        self.ops = OpsLayer()            # ⑤ 运营层：评测、监控、成本
        self.biz = BizLayer()            # ⑥ 商业层：计费、配额、SLA

    def answer(self, question, user):
        docs = self.kb.search(question, scope=user.group)      # 数据层给资料
        plan = self.flow.route(question)                       # 编排层选链路
        ans  = self.llm.generate(question, docs, plan)         # 模型层出答案
        self.ui.show(ans, citations=docs)                      # 体验层带引用
        self.ops.log(question, ans, cost=self.llm.last_cost)   # 运营层记账
        self.biz.charge(user, self.llm.last_cost)              # 商业层计费
        return ans
# 排查问题时按层定位：答案错→模型/数据层，慢→编排层，
#                     用户不来→体验层，钱烧太快→运营/商业层
