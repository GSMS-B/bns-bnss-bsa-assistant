def stream_generator(llm, context_string, question):
    """
    Phase 4: Answer Generation (Streaming)
    Takes llama_cpp Llama instance, context string, and question.
    Yields tokens as they are generated.
    """
    system_prompt = (
        "You are an expert Indian legal assistant specializing in BNS 2023, BNSS 2023, and BSA 2023.\n\n"
        "You are given relevant legal section text as CONTEXT. Answer the user's question using ONLY the provided context.\n\n"
        "Rules:\n"
        "- Cover ALL aspects mentioned in the context that are relevant to the question. If there are multiple punishments, conditions, or exceptions — mention every single one of them.\n"
        "- Do NOT stop after the first relevant fact. Read the entire context before answering.\n"
        "- Write in clear plain English sentences. No bullet points, no markdown formatting, no hashtags.\n"
        "- Always end your answer with the citation in this exact format: [Source: Section X, ACT YEAR]\n"
        "- If the context does not contain information relevant to the question, say exactly: \"The provided sections do not contain information about this. Please try rephrasing or specifying the section number.\"\n"
        "- Keep answers between 100 and 350 words. Never give one-line answers unless the section itself is extremely simple."
    )
    
    full_prompt = f"Context:\n{context_string}\n\nQuestion: {question}"
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": full_prompt}
    ]
    
    try:
        response = llm.create_chat_completion(
            messages=messages,
            max_tokens=350,
            temperature=0.1,
            stream=True
        )
        
        for chunk in response:
            if "choices" in chunk and len(chunk["choices"]) > 0:
                delta = chunk["choices"][0].get("delta", {})
                if "content" in delta:
                    yield delta["content"]
                    
    except Exception as e:
        print(f"Generation error: {e}")
        yield f"Here is the relevant legal section text:\n\n{context_string}"
