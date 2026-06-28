def build_context(chunks):
    """
    Takes list of chunks, returns (context_string, source_cards_html)
    """
    if not chunks:
        context_string = "Section was not found in the database. Please verify the section number."
        source_cards_html = """
        <div class="sources">
          <div class="disclaimer">
            <strong>No matching sections found.</strong> The requested section does not exist in the database.
          </div>
        </div>
        """
        return context_string, source_cards_html
        
    context_parts = []
    cards_html = []
    
    for chunk in chunks:
        # Build context string
        act = chunk.get("act", "Unknown Act")
        section_number = chunk.get("section_number", "Unknown")
        title = chunk.get("section_title", "Unknown Title")
        text = chunk.get("text", "")
        
        context_parts.append(f"--- Section {section_number}, {act}: {title} ---\n{text}")
        
        # Build HTML card
        act_class = ""
        if act == "BNS 2023":
            act_class = "act-bns"
        elif act == "BNSS 2023":
            act_class = "act-bnss"
        elif act == "BSA 2023":
            act_class = "act-bsa"
            
        card = f"""
          <div class="source-item">
            <div class="source-header" onclick="this.nextElementSibling.style.display = this.nextElementSibling.style.display === 'none' ? 'block' : 'none';">
              <span class="source-act {act_class}">{act}</span>
              <span class="source-title">{title}</span>
              <span class="source-sec">§ {section_number}</span>
              <i class="ti ti-chevron-down" style="font-size:14px;color:var(--text-secondary)" aria-hidden="true">▼</i>
            </div>
            <div class="source-body" style="display:none;">{text.replace(chr(10), '<br>')}</div>
          </div>
        """
        cards_html.append(card)
        
    context_string = "\n\n".join(context_parts)
    
    if len(chunks) < 2:
        context_string += "\n\n[Note: Only limited context was found. The answer may be incomplete.]"
        
    source_cards_html = f'<div class="sources">\n{"".join(cards_html)}\n</div>'
    
    return context_string, source_cards_html
