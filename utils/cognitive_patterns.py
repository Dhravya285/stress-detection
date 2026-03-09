PATTERNS = {
    "Overgeneralization": [
        "always", "never", "everyone", "nobody", "everything", "nothing",
        "every time", "no one", "all the time", "whenever", "constantly",
        "every single", "not once", "not ever", "forever", "perpetually"
    ],
    "Catastrophizing": [
        "ruined", "disaster", "worst", "hopeless", "terrible", "awful",
        "destroyed", "end of the world", "catastrophe", "horrible", "unbearable",
        "nightmare", "doomed", "falling apart", "cant get worse", "all is lost",
        "everything is wrong", "nothing will ever", "too late", "no way out"
    ],
    "Burnout": [
        "exhausted", "overwhelmed", "drained", "burned out", "burnt out",
        "no energy", "so tired", "breaking down", "cant anymore", "cannot anymore",
        "cant do this", "done with", "fed up", "running on empty", "no motivation",
        "cant keep up", "too much", "falling behind", "stressed out", "breaking point",
        "mentally tired", "emotionally drained", "cant handle", "overloaded"
    ],
    "Helplessness": [
        "nothing works", "pointless", "give up", "no point", "useless",
        "whats the use", "what is the use", "cant change", "no control",
        "stuck", "trapped", "powerless", "helpless", "no hope", "hopeless",
        "nothing i do", "doesnt matter", "does not matter", "why bother",
        "cant win", "no matter what", "will never change", "impossible"
    ]
}

def detect_cognitive_pattern(text: str) -> list:
    text_lower = text.lower()
    # remove apostrophes so "can't" → "cant" matches
    text_lower = text_lower.replace("'", "").replace("'", "")
    
    detected = []
    for pattern, keywords in PATTERNS.items():
        for word in keywords:
            if word in text_lower:
                detected.append(pattern)
                break
    return detected if detected else ["None"]