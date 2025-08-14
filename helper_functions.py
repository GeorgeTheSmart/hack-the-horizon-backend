# main.py
from unittest import result
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, validator
from typing import List, Dict, Optional, Any, Tuple
import asyncio
import json
import numpy as np
from datetime import datetime, timedelta
import uuid
import time
from datetime import datetime
from database_manager import DatabaseManager
from advanced_curriculum_agent import AdvancedCurriculumRLAgent
from groq import Groq
import os
from collections import defaultdict, deque
import logging
import sqlite3
import re
import requests
from typing import List, Dict, Optional, Any, Tuple, Union
import json
import re
import os
from models import CodeChallenge
DATABASE_PATH = "curriculum.db"
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3"


def calculate_learning_streak(sessions: List[Dict]) -> int:
    """Calculate current learning streak in days"""
    if not sessions:
        return 0
    
    sessions_by_date = defaultdict(list)
    for session in sessions:
        date = datetime.fromisoformat(session['start_time']).date()
        sessions_by_date[date].append(session)
    
    streak = 0
    current_date = datetime.now().date()
    
    while current_date in sessions_by_date:
        streak += 1
        current_date -= timedelta(days=1)
    
    return streak

def calculate_weekly_activity(sessions: List[Dict]) -> Dict:
    """Calculate weekly activity data"""
    week_data = {"Mon": 0, "Tue": 0, "Wed": 0, "Thu": 0, "Fri": 0, "Sat": 0, "Sun": 0}
    total_this_week = 0
    
    for session in sessions:
        session_date = datetime.fromisoformat(session['start_time'])
        if (datetime.now() - session_date).days <= 7:
            day_name = session_date.strftime('%a')
            week_data[day_name] += session['duration'] / 3600  
            total_this_week += session['duration'] / 3600
    
    return {
        "daily_hours": week_data,
        "total_hours": round(total_this_week, 1),
        "change_percentage": 18  
    }

def calculate_user_level(total_xp: int) -> int:
    """Calculate user level based on XP"""
    return min(int(total_xp / 500) + 1, 50) 

def get_user_courses_progress(user_id: str) -> List[Dict]:
    """Get user's courses and their progress"""
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT c.*, AVG(up.progress_percentage) as completion_rate
        FROM courses c
        LEFT JOIN user_progress up ON c.id = up.course_id
        WHERE c.user_id = ?
        GROUP BY c.id
    ''', (user_id,))
    
    courses = []
    for row in cursor.fetchall():
        courses.append({
            "id": row[0],
            "title": row[2],
            "completion_rate": row[-1] or 0
        })
    
    conn.close()
    return courses

def get_current_course_progress(user_id: str) -> Dict:
    """Get current course in progress"""
    courses = get_user_courses_progress(user_id)
    current_course = next((c for c in courses if 0 < c['completion_rate'] < 100), None)
    
    if current_course:
        return {
            "title": current_course['title'],
            "progress_percentage": int(current_course['completion_rate'])
        }
    return {"title": "No active course", "progress_percentage": 0}

def get_recommended_courses(user_id: str) -> List[Dict]:
    """Get recommended courses for user"""
    return [
        {
            "title": "Advanced Python for Data Science",
            "level": "Intermediate",
            "duration": "4 weeks"
        },
        {
            "title": "UX Design Fundamentals",
            "level": "Beginner", 
            "duration": "6 weeks"
        }
    ]

def get_trending_courses() -> List[Dict]:
    """Get trending courses"""
    return [
        {
            "title": "AI Ethics: Responsible Development",
            "learners_count": 1240,
            "rank": 1
        },
        {
            "title": "Blockchain Fundamentals",
            "learners_count": 890,
            "rank": 2
        },
        {
            "title": "Mobile UI Animation Techniques",
            "learners_count": 756,
            "rank": 3
        }
    ]

def get_available_challenges(user_id: str) -> List[Dict]:
    """Get available quick challenges"""
    return [
        {
            "title": "Code Refactoring",
            "duration": "15 min",
            "xp_reward": 50
        },
        {
            "title": "Debug Challenge", 
            "duration": "20 min",
            "xp_reward": 75
        },
        {
            "title": "Design Sprint",
            "duration": "30 min", 
            "xp_reward": 100
        },
        {
            "title": "API Integration",
            "duration": "25 min",
            "xp_reward": 85
        }
    ]

def get_user_achievements(user_id: str) -> List[Dict]:
    """Get user's achievements/badges"""
    return [
        {"name": "Fast Learner", "earned": True, "icon": "🚀"},
        {"name": "Critical Thinker", "earned": True, "icon": "🧠"}, 
        {"name": "Consistent", "earned": True, "icon": "📈"},
        {"name": "Coming Soon", "earned": False, "icon": "🔒"}
    ]

def get_challenge_by_id(challenge_id: str) -> CodeChallenge:
    """Get challenge details by ID - implement based on your data"""
    # You'll need to implement this based on how you store challenges
    sample_challenge = CodeChallenge(
        id=challenge_id,
        title="Array Manipulation",
        description="Implement array sorting function",
        difficulty="medium",
        programming_language="python",
        starter_code="def sort_array(arr):\n    # Your code here\n    pass",
        solution="def sort_array(arr):\n    return sorted(arr)",
        test_cases=[
            {
                "input": {"arr": [3, 1, 4, 1, 5]},
                "expected_output": [1, 1, 3, 4, 5],
                "function_name": "sort_array"
            }
        ],
        hints=["Use built-in sort function", "Consider time complexity"],
        learning_objectives=["Array manipulation", "Sorting algorithms"],
        estimated_time=15
    )
    return sample_challenge
