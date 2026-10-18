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