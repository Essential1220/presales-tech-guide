def search_faq(query: str, top_k: int = 3) -> List[Dict]:
    """
    根据用户查询关键词检索知识库FAQ
    
    参数:
        query: 用户输入的查询文本
        top_k: 返回最相关的前N条结果，默认3条
    
    返回:
        匹配到的FAQ列表，每条包含id, category, question, answer, score(匹配分数)
    """
    if not query or not query.strip():
        return []
    
    query = query.strip().lower()
    scored_results = []
    
    for faq in FAQ_DATA:
        score = 0
        # 关键词匹配：每命中一个关键词加1分
        for keyword in faq["keywords"]:
            if keyword.lower() in query:
                score += 1
        
        # 问题文本部分匹配：查询词出现在问题中加0.5分
        if query in faq["question"].lower():
            score += 0.5
        
        # 分类名称匹配：加0.3分
        if faq["category"].lower() in query:
            score += 0.3
        
        if score > 0:
            scored_results.append({
                "id": faq["id"],
                "category": faq["category"],
                "question": faq["question"],
                "answer": faq["answer"],
                "score": round(score, 2)
            })
    
    # 按匹配分数降序排列，取前top_k条
    scored_results.sort(key=lambda x: x["score"], reverse=True)
    return scored_results[:top_k]
