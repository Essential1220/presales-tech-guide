def detect_intent(text: str, api_key: Optional[str] = None) -> Dict[str, Any]:
    """
    调用DashScope API识别用户输入的意图
    
    参数:
        text: 用户输入的文本
        api_key: 可选，DashScope API Key，不传则从环境变量读取
    
    返回:
        {
            "intent": "consult|complaint|transaction|chat",
            "confidence": 0.95,
            "entities": ["理财", "收益"],
            "reason": "用户在询问理财产品信息"
        }
    """
    if not text or not text.strip():
        return {"intent": "chat", "confidence": 0.0, "entities": [], "reason": "输入为空"}
    
    key = api_key or _get_api_key()
    
    # 构造DashScope OpenAI兼容接口的请求体
    payload = {
        "model": DASHSCOPE_MODEL,
        "messages": [
            {"role": "system", "content": INTENT_SYSTEM_PROMPT},
            {"role": "user", "content": f"请分析以下用户输入的意图：\n{text}"}
        ],
        "temperature": 0.1,  # 低温度保证输出稳定
        "max_tokens": 200,
    }
    
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    
    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.post(DASHSCOPE_API_URL, json=payload, headers=headers)
            response.raise_for_status()
        
        result = response.json()
        content = result["choices"][0]["message"]["content"]
        
        # 清理可能的markdown代码块包裹
        content = content.strip()
        if content.startswith("

class FinancialCSBot:
    """
    金融智能客服机器人
    
    核心流程：
    1. 接收用户消息
    2. 调用意图识别判断用户意图
    3. 根据意图在知识库中检索相关FAQ
    4. 将上下文、知识库结果和用户消息一起发送给LLM
    5. LLM生成最终回复
    6. 记录完整会话历史
    """
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY", "")
        # 会话历史存储：{session_id: [消息列表]}
        self.sessions: Dict[str, List[Dict[str, Any]]] = {}
    
    def process_message(self, user_msg: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        """
        处理用户消息的主入口
        
        参数:
            user_msg: 用户输入的消息文本
            session_id: 会话ID，不传则自动创建新会话
        
        返回:
            {
                "session_id": "xxx",
                "reply": "客服回复内容",
                "intent": {...},           # 意图识别结果
                "faq_hits": [...],         # 知识库命中结果
                "timestamp": 1700000000.0
            }
        """
        session_id = self._ensure_session(session_id)
        
        # 第1步：意图识别
        intent_result = detect_intent(user_msg, api_key=self.api_key)
        
        # 第2步：知识库检索
        faq_results = search_faq(user_msg, top_k=3)
        
        # 第3步：构建LLM消息并生成回复
        messages = self._build_llm_messages(
            session_id, user_msg, intent_result, faq_results
        )
        reply = self._call_llm(messages)
        
        # 第4步：记录会话历史
        timestamp = time.time()
        self.sessions[session_id].append({
            "role": "user",
            "content": user_msg,
            "timestamp": timestamp,
            "intent": intent_result,
        })
        self.sessions[session_id].append({
            "role": "assistant",
            "content": reply,
            "timestamp": timestamp,
        })
        
        return {
            "session_id": session_id,
            "reply": reply,
            "intent": intent_result,
            "faq_hits": faq_results,
            "timestamp": timestamp,
        }
    
    def _build_llm_messages(
        self, session_id: str, user_msg: str, 
        intent_result: Dict, faq_results: List[Dict]
    ) -> List[Dict[str, str]]:
        """构建发送给LLM的消息列表"""
        messages = [{"role": "system", "content": CS_SYSTEM_PROMPT}]
        
        # 如果知识库有命中结果，注入到系统上下文中
        if faq_results:
            kb_context = "【知识库参考信息】\n"
            for i, faq in enumerate(faq_results, 1):
                kb_context += f"{i}. 问：{faq['question']}\n   答：{faq['answer']}\n"
            messages.append({"role": "system", "content": kb_context})
        
        # 注入意图识别结果
        intent_hint = (
            f"【意图识别】用户意图：{intent_result['intent']}，"
            f"置信度：{intent_result['confidence']}，"
            f"实体：{', '.join(intent_result.get('entities', []))}"
        )
        messages.append({"role": "system", "content": intent_hint})
        
        # 加入历史对话（最近10轮，避免token超限）
        history = self.sessions.get(session_id, [])
        recent_history = history[-20:]  # 最近20条消息（10轮对话）
        for msg in recent_history:
            messages.append({"role": msg["role"], "content": msg["content"]})
        
        # 加入当前用户消息
        messages.append({"role": "user", "content": user_msg})
        
        return messages
