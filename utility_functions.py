from typing import List, Dict, Optional, Any, Tuple


def get_next_level(current_level: str) -> str:
    """Get the next assessment level"""
    levels = ["fundamentals", "intermediate", "advanced"]
    try:
        current_index = levels.index(current_level)
        if current_index < len(levels) - 1:
            return levels[current_index + 1]
        else:
            return "completed"  # All levels completed
    except ValueError:
        return "fundamentals"  # Default to start

def determine_user_starting_level(user_profile: Dict) -> str:
    """Determine appropriate starting level based on user profile"""
    knowledge_level = user_profile.get('knowledge_level', 0)
    
    if knowledge_level >= 7:
        return "advanced"
    elif knowledge_level >= 4:
        return "intermediate"
    else:
        return "fundamentals"
