import json
import re
from typing import Optional
from llama_cpp import LlamaGrammar

# ─────────────────────────────────────────────
# ACT PATTERNS
# ─────────────────────────────────────────────

ACT_PATTERNS = [
    # BNS — new name, old name, abbreviation
    (r'\bBharatiya\s+Nyaya\s+Sanhita\b',          'BNS 2023'),
    (r'\bNyaya\s+Sanhita\b',                       'BNS 2023'),
    (r'\bBhartiya\s+Nyaya\s+Sanhita\b',            'BNS 2023'),  # misspelling
    (r'\bBharatia\s+Nyaya\s+Sanhita\b',            'BNS 2023'),  # misspelling
    (r'\bBNS\b',                                   'BNS 2023'),
    (r'\bIndian\s+Penal\s+Code\b',                 'BNS 2023'),  # old act
    (r'\bIPC\b',                                   'BNS 2023'),  # old act

    # BNSS — new name, old name, abbreviation
    (r'\bBharatiya\s+Nagarik\s+Suraksha\s+Sanhita\b', 'BNSS 2023'),
    (r'\bBhartiya\s+Nagarik\s+Suraksha\s+Sanhita\b',  'BNSS 2023'),  # misspelling
    (r'\bNagarik\s+Suraksha\s+Sanhita\b',          'BNSS 2023'),
    (r'\bNagarik\s+Suraksha\b',                    'BNSS 2023'),
    (r'\bBNSS\b',                                  'BNSS 2023'),
    (r'\bCr\.?\s*P\.?\s*C\.?\b',                   'BNSS 2023'),  # CrPC / Cr.P.C
    (r'\bCode\s+of\s+Criminal\s+Procedure\b',      'BNSS 2023'),  # old act
    (r'\bCriminal\s+Procedure\s+Code\b',           'BNSS 2023'),  # old act

    # BSA — new name, old name, abbreviation
    (r'\bBharatiya\s+Sakshya\s+Adhiniyam\b',       'BSA 2023'),
    (r'\bBhartiya\s+Sakshya\s+Adhiniyam\b',        'BSA 2023'),  # misspelling
    (r'\bSakshya\s+Adhiniyam\b',                   'BSA 2023'),
    (r'\bBSA\b',                                   'BSA 2023'),
    (r'\bIndian\s+Evidence\s+Act\b',               'BSA 2023'),  # old act
    (r'\bEvidence\s+Act\b',                        'BSA 2023'),  # old act
    (r'\bIEA\b',                                   'BSA 2023'),  # old abbreviation
]

# ─────────────────────────────────────────────
# SECTION PATTERNS
# ─────────────────────────────────────────────

SECTION_PATTERNS = [
    # u/s variants (most common Indian legal shorthand)
    r'\bu\s*/\s*s\.?\s*(\d+)',

    # "under section / under sec / as per section / provided under section"
    r'\bunder\s+(?:section|sec\.?)\s*(\d+)',
    r'\bas\s+per\s+(?:section|sec\.?)\s*(\d+)',
    r'\bprovided\s+under\s+(?:section|sec\.?)\s*(\d+)',
    r'\breferred\s+to\s+in\s+(?:section|sec\.?)\s*(\d+)',
    r'\bdefined\s+(?:in|under)\s+(?:section|sec\.?)\s*(\d+)',

    # Standard "section N" in all its forms
    r'\bsection\s+(\d+)',
    r'\bsec(?:tion)?\.?\s*(\d+)',

    # Single letter "s." variants
    r'\bs\.\s*(\d+)',
    r'\bs\s*/\s*(\d+)',

    # ACT + number (e.g. "BNS 64", "BNSS 173", "BSA 60")
    # Only extract number when preceded by known act abbreviation
    r'\b(?:BNS|BNSS|BSA)\s*[-/]?\s*(\d+)',

    # Number + ACT (e.g. "64 BNS", "64 of BNS", "173, BNSS")
    r'\b(\d+)\s*(?:of\s+)?(?:BNS|BNSS|BSA)\b',
    r'\b(\d+)\s*,\s*(?:BNS|BNSS|BSA)\b',

    # Hindi: dhara N (less common but valid)
    r'\bdhara\s+(\d+)',
]

# Sub-clause pattern (strip from section number after extraction)
SUBCLAUSE_PATTERN = re.compile(r'(\d+)\s*(?:\(\s*[0-9a-z]+\s*\))*')


def extract_acts(text: str) -> list[str]:
    """Extract act names from text using regex. Returns deduplicated list."""
    found = []
    for pattern, act_name in ACT_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            if act_name not in found:
                found.append(act_name)
    return found


def extract_section_numbers(text: str) -> list[str]:
    """
    Extract section numbers from text using all patterns.
    Returns deduplicated list of section number strings (digits only, no sub-clauses).
    """
    found = []
    for pattern in SECTION_PATTERNS:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        for match in matches:
            num = match if isinstance(match, str) else match[0]
            base = SUBCLAUSE_PATTERN.match(num)
            if base:
                num = base.group(1)
            if num.isdigit() and 1 <= int(num) <= 999:
                if num not in found:
                    found.append(num)
    return found


# --- LLM Grammar ---
GRAMMAR_TEXT = r'''
root ::= "{" ws "\"keywords\":" ws str-array "," ws "\"query_type\":" ws query-type "}" ws
query-type ::= "\"definitional\"" | "\"scenario\"" | "\"elements\"" | "\"exceptions\"" | "\"consequence\"" | "\"section\""
str-array ::= "[" ws (string ("," ws string)*)? "]"
string ::= "\"" [^"]* "\""
ws ::= [ \t\n]*
'''

def analyze(llm, question):
    """
    Phase 1: Query Understanding
    Uses Grammar-constrained LLM for keywords/query_type, and Regex for deterministic section/act extraction.
    """
    prompt = f"""Extract structured information from this legal question.
Return ONLY a JSON object with these fields:
- keywords: list of 1-4 key terms. You MUST focus entirely on the MAIN CRIME or core legal subject (e.g., "rape", "theft"). Do NOT extract consequence words like "punishment", "penalty", or "bail", as they distract the search from the main crime. HOWEVER, if and only if the question is a complex scenario (e.g., "A man breaks into a house..."), you should infer and capture the proper legal terms necessary to answer the scenario based on your training.
- query_type: one of definitional/scenario/elements/exceptions/consequence/section

Question: {question}

JSON only:"""

    # 1. Regex Extraction (Deterministic)
    acts_regex = extract_acts(question)
    sections_regex = extract_section_numbers(question)

    # 2. LLM Extraction (Semantic)
    try:
        grammar = LlamaGrammar.from_string(GRAMMAR_TEXT)
        response = llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            grammar=grammar,
            max_tokens=200,
            temperature=0.1
        )
        
        content = response["choices"][0]["message"]["content"].strip()
        parsed = json.loads(content)
        
    except Exception as e:
        print(f"Grammar/JSON parsing failed: {e}. Falling back to basic keywords.")
        words = re.findall(r'\b[a-z]{5,}\b', question.lower())
        parsed = {
            "keywords": list(set(words))[:5],
            "query_type": "definitional"
        }

    # 3. Combine
    parsed["acts"] = acts_regex
    parsed["section_numbers"] = sections_regex
    
    print(f"\n--- PHASE 1: QUERY ANALYZER ---")
    print(f"Regex Acts Found: {acts_regex}")
    print(f"Regex Sections Found: {sections_regex}")
    print(f"Final Structured Output: {json.dumps(parsed, indent=2)}")
    
    return parsed
