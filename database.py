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
from code_executor import CodeExecutor
from models import PersonalizedCourse, LearningObjective, CourseModule, UserResponse, LEVEL_BASED_ASSESSMENT_QUESTIONS, LearningSession, SingleQuestionResponse, CodeChallenge, ChallengeSubmission, UserCreate
DATABASE_PATH = "curriculum.db"
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3"



def init_database():
    """Initialize SQLite database with all necessary tables"""
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            phone_number TEXT UNIQUE NOT NULL,
            name TEXT,
            email TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_active TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            is_active BOOLEAN DEFAULT TRUE,
            current_level TEXT DEFAULT 'fundamentals',
            current_question_index INTEGER DEFAULT 0,
            assessment_completed BOOLEAN DEFAULT FALSE
        )
    ''')
    
    # Rest of your existing table creation code remains the same...
    # (Keep all other CREATE TABLE statements as they are)
    
    # User profiles table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS user_profiles (
        user_id TEXT PRIMARY KEY,
        knowledge_level REAL DEFAULT 0,
        learning_speed REAL DEFAULT 0,
        confidence_pattern TEXT DEFAULT 'medium',
        strong_areas TEXT,  -- JSON array
        weak_areas TEXT,    -- JSON array
        learning_style TEXT DEFAULT 'textual',
        recommended_starting_level TEXT DEFAULT 'beginner',
        focus_areas TEXT,   -- JSON array
        total_study_time REAL DEFAULT 0,
        courses_completed INTEGER DEFAULT 0,
        avg_performance REAL DEFAULT 0,
        last_assessment_date TIMESTAMP,
        total_xp INTEGER DEFAULT 0,
        current_level INTEGER DEFAULT 1,
        learning_streak INTEGER DEFAULT 0,
        playback_speed REAL DEFAULT 1.0,
        cognitive_load_capacity REAL DEFAULT 5.0,
        attention_span INTEGER DEFAULT 30,
        preferred_difficulty_progression TEXT DEFAULT 'gradual',
        motivation_factors TEXT, -- JSON array
        learning_goals TEXT,     -- JSON array
        total_sessions INTEGER DEFAULT 0,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users (id)
    )
''')

    
    # Courses table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS courses (
            id TEXT PRIMARY KEY,
            user_id TEXT,
            title TEXT NOT NULL,
            description TEXT,
            estimated_duration REAL,
            difficulty_progression TEXT, -- JSON array
            modules TEXT,                -- JSON serialized modules
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            is_active BOOLEAN DEFAULT TRUE,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    
    # Learning sessions table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS learning_sessions (
            id TEXT PRIMARY KEY,
            user_id TEXT,
            course_id TEXT,
            module_id TEXT,
            start_time TIMESTAMP,
            end_time TIMESTAMP,
            duration REAL,
            performance_score REAL,
            engagement_score REAL,
            completion_rate REAL,
            difficulty_rating INTEGER,
            cognitive_load REAL,
            mistakes_made INTEGER,
            hints_used INTEGER,
            notes TEXT,
            FOREIGN KEY (user_id) REFERENCES users (id),
            FOREIGN KEY (course_id) REFERENCES courses (id)
        )
    ''')
    
    # RL Agent states and actions table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS rl_agent_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT,
            state_representation TEXT,
            action TEXT,
            reward REAL,
            next_state TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            q_value REAL,
            exploration_factor REAL,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    
    # Assessment responses table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS assessment_responses (
            id TEXT PRIMARY KEY,
            user_id TEXT,
            question_id TEXT,
            answer TEXT,
            confidence_level INTEGER,
            time_taken REAL,
            is_correct BOOLEAN,
            difficulty_level INTEGER,
            category TEXT,
            level_name TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    
    # User assessment progress table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS user_assessment_progress (
            user_id TEXT PRIMARY KEY,
            current_level TEXT DEFAULT 'fundamentals',
            current_question_index INTEGER DEFAULT 0,
            completed_levels TEXT,  -- JSON array of completed levels
            level_scores TEXT,      -- JSON object with scores per level
            assessment_state TEXT DEFAULT 'in_progress',  -- in_progress, completed, failed
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')

    # Interactive content submissions table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS interactive_submissions (
            id TEXT PRIMARY KEY,
            user_id TEXT,
            content_id TEXT,
            content_type TEXT,  -- 'coding_challenge', 'puzzle', 'quiz'
            submission_data TEXT,  -- JSON with submitted code/answers
            result_data TEXT,      -- JSON with test results/scores
            score REAL,
            attempts INTEGER DEFAULT 1,
            completed BOOLEAN DEFAULT FALSE,
            time_spent REAL,       -- seconds
            hints_used INTEGER DEFAULT 0,
            submitted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')

    # User progress tracking table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS user_progress (
            id TEXT PRIMARY KEY,
            user_id TEXT,
            course_id TEXT,
            module_id TEXT,
            content_id TEXT,
            content_type TEXT,     -- 'tutorial', 'challenge', 'puzzle', 'project', 'module'
            status TEXT DEFAULT 'not_started',  -- 'not_started', 'in_progress', 'completed'
            progress_percentage REAL DEFAULT 0.0,
            time_spent REAL DEFAULT 0.0,
            last_accessed TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            completion_date TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id),
            FOREIGN KEY (course_id) REFERENCES courses (id)
        )
    ''')

    # Code execution logs table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS code_execution_logs (
            id TEXT PRIMARY KEY,
            user_id TEXT,
            challenge_id TEXT,
            submitted_code TEXT,
            execution_result TEXT,  -- JSON with test results
            score REAL,
            execution_time REAL,
            error_message TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')

    # User learning goals table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS user_learning_goals (
            user_id TEXT PRIMARY KEY,
            goal TEXT NOT NULL,
            description TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')

    # Run once when initializing DB
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS quiz_results (
        id TEXT PRIMARY KEY,
        user_id TEXT,
        question_id TEXT,
        score REAL,
        feedback TEXT,
        created_at TIMESTAMP
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS quiz_summary (
        id TEXT PRIMARY KEY,
        user_id TEXT,
        avg_score REAL,
        suggested_level TEXT,
        created_at TIMESTAMP
    )
    """)


    # User topic selection table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS user_topic_selection (
            user_id TEXT PRIMARY KEY,
            topic TEXT NOT NULL,
            subtopics TEXT,  -- JSON array
            selected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')

    # Topic assessments table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS topic_assessments (
            id TEXT PRIMARY KEY,
            user_id TEXT,
            topic TEXT,
            question_id TEXT,
            answer TEXT,
            confidence_level INTEGER,
            time_taken REAL,
            score REAL,
            level_determined TEXT,
            category TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')

    # User topic progress table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS user_topic_progress (
            user_id TEXT,
            topic TEXT,
            current_level TEXT,
            assessment_score REAL,
            last_assessed TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (user_id, topic),
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')

    # User learning preferences table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS user_learning_preferences (
            user_id TEXT PRIMARY KEY,
            duration_weeks INTEGER,
            daily_time_minutes INTEGER,
            learning_style TEXT DEFAULT 'mixed',
            difficulty_preference TEXT DEFAULT 'adaptive',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')

    # Course milestones table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS course_milestones (
            id TEXT PRIMARY KEY,
            user_id TEXT,
            course_id TEXT,
            week INTEGER,
            milestone TEXT,
            deliverables TEXT,  -- JSON array
            status TEXT DEFAULT 'pending',
            completed_at TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id),
            FOREIGN KEY (course_id) REFERENCES courses (id)
        )
    ''')

    # Daily schedule table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS daily_schedule (
            id TEXT PRIMARY KEY,
            user_id TEXT,
            course_id TEXT,
            module_id TEXT,
            week INTEGER,
            day INTEGER,
            content TEXT,
            activities TEXT,  -- JSON array
            duration_minutes INTEGER,
            status TEXT DEFAULT 'pending',
            completed_at TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id),
            FOREIGN KEY (course_id) REFERENCES courses (id)
        )
    ''')
   
    # Groups table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS user_groups (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT,
            members_count INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Group memberships
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS group_memberships (
            id TEXT PRIMARY KEY,
            user_id TEXT,
            group_id TEXT,
            joined_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id),
            FOREIGN KEY (group_id) REFERENCES user_groups (id)
        )
    ''')
    
    # Discussion rooms
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS discussion_rooms (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT,
            status TEXT DEFAULT 'active',
            participants_count INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # User achievements
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS user_achievements (
            id TEXT PRIMARY KEY,
            user_id TEXT,
            achievement_type TEXT,
            achievement_name TEXT,
            earned_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    
    # XP tracking
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS user_xp_log (
            id TEXT PRIMARY KEY,
            user_id TEXT,
            xp_earned INTEGER,
            source TEXT, -- 'challenge', 'course_completion', 'streak', 'module_completion'
            earned_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    
    conn.commit()
    conn.close()


def update_database_schema():
    """Update database schema to add missing columns"""
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    
    # Check if last_active column exists in users table
    cursor.execute("PRAGMA table_info(users)")
    columns = [row[1] for row in cursor.fetchall()]
    
    if 'last_active' not in columns:
        try:
            cursor.execute('ALTER TABLE users ADD COLUMN last_active TIMESTAMP DEFAULT CURRENT_TIMESTAMP')
            print("Added last_active column to users table")
        except sqlite3.Error as e:
            print(f"Error adding last_active column: {e}")
    
    # Check if total_sessions column exists in user_profiles table
    cursor.execute("PRAGMA table_info(user_profiles)")
    profile_columns = [row[1] for row in cursor.fetchall()]
    
    if 'total_sessions' not in profile_columns:
        try:
            cursor.execute('ALTER TABLE user_profiles ADD COLUMN total_sessions INTEGER DEFAULT 0')
            print("Added total_sessions column to user_profiles table")
        except sqlite3.Error as e:
            print(f"Error adding total_sessions column: {e}")
    
    # Update estimated_duration to REAL if it's INTEGER
    cursor.execute("PRAGMA table_info(courses)")
    course_columns = {row[1]: row[2] for row in cursor.fetchall()}
    
    # Sample challenges data - you can store this in database later
    SAMPLE_CHALLENGES = {
        "code_refactor_1": CodeChallenge(
            id="code_refactor_1",
            title="Code Refactoring",
            description="Refactor this messy function to be more readable",
            difficulty="easy",
            programming_language="python",
            starter_code="def calc(x,y,z):\n    return x+y*z if z>0 else x-y",
            solution="def calculate_result(base, multiplier, factor):\n    if factor > 0:\n        return base + (multiplier * factor)\n    else:\n        return base - multiplier",
            test_cases=[
                {"input": {"x": 10, "y": 5, "z": 2}, "expected_output": 20, "function_name": "calc"},
                {"input": {"x": 10, "y": 5, "z": -1}, "expected_output": 5, "function_name": "calc"}
            ],
            hints=["Use descriptive variable names", "Add clear logic flow"],
            learning_objectives=["Code readability", "Best practices"],
            estimated_time=15
        )
    }
    
    if course_columns.get('estimated_duration') == 'INTEGER':
        try:
            # SQLite doesn't support ALTER COLUMN, so we'll work around it
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS courses_new (
                    id TEXT PRIMARY KEY,
                    user_id TEXT,
                    title TEXT NOT NULL,
                    description TEXT,
                    estimated_duration REAL,
                    difficulty_progression TEXT,
                    modules TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    is_active BOOLEAN DEFAULT TRUE,
                    FOREIGN KEY (user_id) REFERENCES users (id)
                )
            ''')
            
            cursor.execute('INSERT INTO courses_new SELECT * FROM courses')
            cursor.execute('DROP TABLE courses')
            cursor.execute('ALTER TABLE courses_new RENAME TO courses')
            print("Updated estimated_duration column to REAL type")
        except sqlite3.Error as e:
            print(f"Error updating estimated_duration column: {e}")
    
    conn.commit()
    conn.close()


def add_new_tables():
    """Add tables for new features if they don't exist"""
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    
    # Check existing tables
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    existing_tables = {row[0] for row in cursor.fetchall()}
    
    # Add missing tables
    tables_to_add = {
        'user_learning_goals': '''
            CREATE TABLE IF NOT EXISTS user_learning_goals (
                user_id TEXT PRIMARY KEY,
                goal TEXT NOT NULL,
                description TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''',
        'user_topic_selection': '''
            CREATE TABLE IF NOT EXISTS user_topic_selection (
                user_id TEXT PRIMARY KEY,
                topic TEXT NOT NULL,
                subtopics TEXT,
                selected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''',
        'topic_assessments': '''
            CREATE TABLE IF NOT EXISTS topic_assessments (
                id TEXT PRIMARY KEY,
                user_id TEXT,
                topic TEXT,
                question_id TEXT,
                answer TEXT,
                confidence_level INTEGER,
                time_taken REAL,
                score REAL,
                level_determined TEXT,
                category TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''',
        'user_topic_progress': '''
            CREATE TABLE IF NOT EXISTS user_topic_progress (
                user_id TEXT,
                topic TEXT,
                current_level TEXT,
                assessment_score REAL,
                last_assessed TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (user_id, topic),
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''',
        'user_learning_preferences': '''
            CREATE TABLE IF NOT EXISTS user_learning_preferences (
                user_id TEXT PRIMARY KEY,
                duration_weeks INTEGER,
                daily_time_minutes INTEGER,
                learning_style TEXT DEFAULT 'mixed',
                difficulty_preference TEXT DEFAULT 'adaptive',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''',
        'course_milestones': '''
            CREATE TABLE IF NOT EXISTS course_milestones (
                id TEXT PRIMARY KEY,
                user_id TEXT,
                course_id TEXT,
                week INTEGER,
                milestone TEXT,
                deliverables TEXT,
                status TEXT DEFAULT 'pending',
                completed_at TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id),
                FOREIGN KEY (course_id) REFERENCES courses (id)
            )
        ''',
        'daily_schedule': '''
            CREATE TABLE IF NOT EXISTS daily_schedule (
                id TEXT PRIMARY KEY,
                user_id TEXT,
                course_id TEXT,
                module_id TEXT,
                week INTEGER,
                day INTEGER,
                content TEXT,
                activities TEXT,
                duration_minutes INTEGER,
                status TEXT DEFAULT 'pending',
                completed_at TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id),
                FOREIGN KEY (course_id) REFERENCES courses (id)
            )
        '''
    }
    
    for table_name, create_sql in tables_to_add.items():
        if table_name not in existing_tables:
            try:
                cursor.execute(create_sql)
                print(f"Created table: {table_name}")
            except sqlite3.Error as e:
                print(f"Error creating table {table_name}: {e}")
    
    conn.commit()
    conn.close()