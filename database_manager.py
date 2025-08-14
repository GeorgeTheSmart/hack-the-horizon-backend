import sqlite3
import json
from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel, validator
from typing import List, Dict, Optional, Any, Tuple
import json
from datetime import datetime, timedelta
import uuid
import os
import logging
import sqlite3
import re
from typing import List, Dict, Optional, Any, Tuple, Union
import json
import re
import os
import numpy as np

# Configure logging

DATABASE_PATH = "curriculum.db"
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def calculate_user_level(total_xp: int) -> int:
    """Calculate user level based on XP"""
    return min(int(total_xp / 500) + 1, 50) 

class LearningSession(BaseModel):
    user_id: str
    course_id: str
    module_id: str
    duration: float
    performance_score: float  # 0-1
    engagement_score: float   # 0-1
    completion_rate: float    # 0-1
    difficulty_rating: int    # 1-10
    cognitive_load: float     # 1-10
    mistakes_made: int
    hints_used: int
    notes: Optional[str] = None

class LearningObjective(BaseModel):
    id: str
    title: str
    description: str
    difficulty_level: int  # 1-10 scale
    prerequisites: List[str]
    estimated_time: float  
    cognitive_load: float 

class CourseModule(BaseModel):
    id: str
    title: str
    description: str
    objectives: List[LearningObjective]
    content: str
    exercises: List[Dict]
    difficulty_level: int
    estimated_time: float  # CHANGED: Allow float hours
    prerequisite_modules: List[str]

class PersonalizedCourse(BaseModel):
    user_id: str
    course_id: str
    title: str
    description: str
    modules: List[CourseModule]
    estimated_duration: float  # CHANGED: Allow float hours
    difficulty_progression: List[int]
    adaptive_parameters: Dict[str, Any]

class UserCreate(BaseModel):
    phone_number: str
    name: Optional[str] = None
    email: Optional[str] = None
    
    @validator('phone_number')
    def validate_phone(cls, v):
        phone_pattern = re.compile(r'^\+?1?[-.\s]?(\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4})$|^\+?91[-.\s]?(\d{10})$')
        if not phone_pattern.match(v):
            raise ValueError('Invalid phone number format')
        return v


class UserResponse(BaseModel):
    question_id: str
    answer: str
    confidence_level: int  
    time_taken: float 


class DatabaseManager:
    @staticmethod
    def create_user(phone_number: str, name: str = None, email: str = None) -> str:
        """Create a new user and return user ID"""
        user_id = str(uuid.uuid4())
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        try:
            # First, check if user already exists
            cursor.execute('SELECT id FROM users WHERE phone_number = ?', (phone_number,))
            if cursor.fetchone():
                raise HTTPException(status_code=400, detail="Phone number already exists")
            
            cursor.execute('''
                INSERT INTO users (id, phone_number, name, email, created_at, last_active)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (user_id, phone_number, name, email, datetime.now(), datetime.now()))
            
            # Create initial user profile with all required fields
            cursor.execute('''
                INSERT INTO user_profiles (
                    user_id, knowledge_level, learning_speed, confidence_pattern,
                    strong_areas, weak_areas, learning_style, recommended_starting_level,
                    focus_areas, total_study_time, courses_completed, avg_performance,
                    total_xp, current_level, learning_streak, playback_speed,
                    cognitive_load_capacity, attention_span, preferred_difficulty_progression,
                    motivation_factors, learning_goals, total_sessions, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                user_id, 0.0, 0.0, 'medium',
                '[]', '[]', 'textual', 'beginner',
                '[]', 0.0, 0, 0.0,
                0, 1, 0, 1.0,
                5.0, 30, 'gradual',
                '[]', '[]', 0, datetime.now()
            ))
            
            # Create initial assessment progress
            cursor.execute('''
                INSERT INTO user_assessment_progress (
                    user_id, current_level, current_question_index, completed_levels,
                    level_scores, assessment_state, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (user_id, 'fundamentals', 0, '[]', '{}', 'in_progress', datetime.now()))
            
            conn.commit()
            return user_id
            
        except sqlite3.IntegrityError as e:
            logger.error(f"Database integrity error: {e}")
            raise HTTPException(status_code=400, detail="Phone number already exists")
        except Exception as e:
            logger.error(f"Error creating user: {e}")
            conn.rollback()
            raise HTTPException(status_code=500, detail=f"Failed to create user: {str(e)}")
        finally:
            conn.close()  
    @staticmethod
    def get_user_by_phone(phone_number: str) -> Optional[Dict]:
        """Get user by phone number"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                SELECT u.*, up.*
                FROM users u
                LEFT JOIN user_profiles up ON u.id = up.user_id
                WHERE u.phone_number = ?
            ''', (phone_number,))
            
            row = cursor.fetchone()
            
            if row:
                # Get column names
                columns = [description[0] for description in cursor.description]
                user_data = dict(zip(columns, row))
                
                # Parse JSON fields safely
                json_fields = ['completed_levels', 'level_scores', 'strong_areas', 'weak_areas', 
                            'focus_areas', 'motivation_factors', 'learning_goals']
                
                for field in json_fields:
                    if user_data.get(field):
                        try:
                            user_data[field] = json.loads(user_data[field])
                        except (json.JSONDecodeError, TypeError):
                            user_data[field] = [] if field in ['completed_levels', 'strong_areas', 
                                                            'weak_areas', 'focus_areas', 
                                                            'motivation_factors', 'learning_goals'] else {}
                    else:
                        user_data[field] = [] if field in ['completed_levels', 'strong_areas', 
                                                        'weak_areas', 'focus_areas', 
                                                        'motivation_factors', 'learning_goals'] else {}
                
                return user_data
            return None
            
        except Exception as e:
            logger.error(f"Error getting user by phone: {e}")
            return None
        finally:
            conn.close()  
    @staticmethod
    def update_assessment_progress(user_id: str, current_level: str, current_question_index: int, 
                                 completed_levels: List[str] = None, level_scores: Dict = None, 
                                 assessment_state: str = 'in_progress'):
        """Update user's assessment progress"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        update_data = {
            'current_level': current_level,
            'current_question_index': current_question_index,
            'assessment_state': assessment_state
        }
        
        if completed_levels is not None:
            update_data['completed_levels'] = json.dumps(completed_levels)
        if level_scores is not None:
            update_data['level_scores'] = json.dumps(level_scores)
        
        # Build dynamic update query
        set_clauses = [f"{key} = ?" for key in update_data.keys()]
        values = list(update_data.values())
        values.append(user_id)
        
        cursor.execute(f'''
            UPDATE user_assessment_progress 
            SET {', '.join(set_clauses)}, updated_at = CURRENT_TIMESTAMP
            WHERE user_id = ?
        ''', values)
        
        conn.commit()
        conn.close()
    
    @staticmethod
    def update_user_xp(user_id: str, xp_earned: int, source: str):
        """Update user XP and level"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        # Log XP gain
        cursor.execute('''
            INSERT INTO user_xp_log (id, user_id, xp_earned, source)
            VALUES (?, ?, ?, ?)
        ''', (str(uuid.uuid4()), user_id, xp_earned, source))
        
        # Get current total XP
        cursor.execute('''
            SELECT COALESCE(SUM(xp_earned), 0) as total_xp FROM user_xp_log WHERE user_id = ?
        ''', (user_id,))
        total_xp = cursor.fetchone()[0]
        
        # Update user profile
        cursor.execute('''
            UPDATE user_profiles 
            SET total_xp = ?, current_level = ?
            WHERE user_id = ?
        ''', (total_xp, calculate_user_level(total_xp), user_id))
        
        conn.commit()
        conn.close()
    
    @staticmethod
    def update_user_profile(user_id: str, profile_data: Dict):
        """Update user profile with safe column checking"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        # Get existing column names for both tables
        cursor.execute("PRAGMA table_info(user_profiles)")
        profile_columns = {row[1] for row in cursor.fetchall()}
        
        cursor.execute("PRAGMA table_info(users)")
        user_columns = {row[1] for row in cursor.fetchall()}
        
        # Prepare JSON fields
        json_fields = ['strong_areas', 'weak_areas', 'focus_areas', 'motivation_factors', 'learning_goals']
        for field in json_fields:
            if field in profile_data and isinstance(profile_data[field], list):
                profile_data[field] = json.dumps(profile_data[field])
        
        # Separate profile updates from user updates
        profile_updates = {}
        user_updates = {}
        
        for key, value in profile_data.items():
            if key not in ['id', 'user_id', 'created_at']:
                if key in profile_columns:
                    profile_updates[key] = value
                elif key in user_columns:
                    user_updates[key] = value
                else:
                    logger.warning(f"Column {key} not found in either user_profiles or users table")
        
        # Update user_profiles table
        if profile_updates:
            profile_fields = []
            profile_values = []
            for key, value in profile_updates.items():
                profile_fields.append(f"{key} = ?")
                profile_values.append(value)
            
            profile_values.append(user_id)
            profile_query = f'''
                UPDATE user_profiles 
                SET {', '.join(profile_fields)}, updated_at = CURRENT_TIMESTAMP
                WHERE user_id = ?
            '''
            cursor.execute(profile_query, profile_values)
        
        # Update users table
        if user_updates:
            user_fields = []
            user_values = []
            for key, value in user_updates.items():
                user_fields.append(f"{key} = ?")
                user_values.append(value)
            
            user_values.append(user_id)
            user_query = f'''
                UPDATE users 
                SET {', '.join(user_fields)}
                WHERE id = ?
            '''
            cursor.execute(user_query, user_values)
        
        conn.commit()
        conn.close()
    
    @staticmethod
    def save_learning_session(session_data: LearningSession) -> str:
        """Save learning session to database"""
        session_id = str(uuid.uuid4())
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO learning_sessions 
            (id, user_id, course_id, module_id, start_time, end_time, duration,
             performance_score, engagement_score, completion_rate, difficulty_rating,
             cognitive_load, mistakes_made, hints_used, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            session_id, session_data.user_id, session_data.course_id, session_data.module_id,
            datetime.now() - timedelta(seconds=session_data.duration), datetime.now(), session_data.duration,
            session_data.performance_score, session_data.engagement_score, session_data.completion_rate,
            session_data.difficulty_rating, session_data.cognitive_load, session_data.mistakes_made,
            session_data.hints_used, session_data.notes
        ))
        
        conn.commit()
        conn.close()
        return session_id
    
    @staticmethod
    def get_user_learning_sessions(user_id: str, limit: int = 10) -> List[Dict]:
        """Get recent learning sessions for user"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM learning_sessions 
            WHERE user_id = ? 
            ORDER BY start_time DESC 
            LIMIT ?
        ''', (user_id, limit))
        
        columns = [description[0] for description in cursor.description]
        sessions = [dict(zip(columns, row)) for row in cursor.fetchall()]
        
        conn.close()
        return sessions
    
    @staticmethod
    def save_course(course: PersonalizedCourse):
        """Save personalized course to database"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT OR REPLACE INTO courses 
            (id, user_id, title, description, estimated_duration, difficulty_progression, modules)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            course.course_id, course.user_id, course.title, course.description,
            course.estimated_duration, json.dumps(course.difficulty_progression),
            json.dumps([module.dict() for module in course.modules])
        ))
        
        conn.commit()
        conn.close()
    
    @staticmethod
    def get_course(course_id: str) -> Optional[Dict]:
        """Get course by ID"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM courses WHERE id = ?', (course_id,))
        row = cursor.fetchone()
        
        if row:
            columns = [description[0] for description in cursor.description]
            course_data = dict(zip(columns, row))
            
            # Parse JSON fields
            if course_data.get('difficulty_progression'):
                course_data['difficulty_progression'] = json.loads(course_data['difficulty_progression'])
            if course_data.get('modules'):
                course_data['modules'] = json.loads(course_data['modules'])
            
            conn.close()
            return course_data
        
        conn.close()
        return None

    @staticmethod
    def save_assessment_response(user_id: str, response: UserResponse, question_data: Dict, level_name: str):
        """Save assessment response to database"""
        try:
            conn = sqlite3.connect(DATABASE_PATH)
            cursor = conn.cursor()
            
            # Simple correctness check based on keywords
            expected_keywords = question_data.get("expected_keywords", [])
            answer_lower = response.answer.lower()
            keyword_matches = sum(1 for keyword in expected_keywords if keyword.lower() in answer_lower)
            is_correct = keyword_matches >= len(expected_keywords) * 0.5 if expected_keywords else None
            
            cursor.execute('''
                INSERT INTO assessment_responses 
                (id, user_id, question_id, answer, confidence_level, time_taken, is_correct, 
                 difficulty_level, category, level_name)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                str(uuid.uuid4()), user_id, response.question_id, response.answer,
                response.confidence_level, response.time_taken, is_correct,
                question_data.get("difficulty", 5), question_data.get("category", "general"), level_name
            ))
            
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Error saving assessment response: {e}")
    
    @staticmethod
    def get_user_profile(user_id: str) -> Optional[Dict]:
        """Get comprehensive user profile"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT u.*, up.*
            FROM users u
            LEFT JOIN user_profiles up ON u.id = up.user_id
            WHERE u.id = ?
        ''', (user_id,))
        
        row = cursor.fetchone()
        if not row:
            conn.close()
            return None
        
        columns = [description[0] for description in cursor.description]
        profile = dict(zip(columns, row))
        
        # Parse JSON fields
        json_fields = ['strong_areas', 'weak_areas', 'focus_areas', 'motivation_factors', 'learning_goals']
        for field in json_fields:
            if profile.get(field):
                try:
                    profile[field] = json.loads(profile[field])
                except json.JSONDecodeError:
                    profile[field] = []
            else:
                profile[field] = []
        
        conn.close()
        return profile
    
    @staticmethod
    def get_assessment_progress(user_id: str) -> Optional[Dict]:
        """Get user's assessment progress"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM user_assessment_progress WHERE user_id = ?
        ''', (user_id,))
        
        row = cursor.fetchone()
        conn.close()
        
        if row:
            columns = [description[0] for description in cursor.description]
            progress = dict(zip(columns, row))
            
            # Parse JSON fields
            json_fields = ['completed_levels', 'level_scores']
            for field in json_fields:
                if progress.get(field):
                    try:
                        progress[field] = json.loads(progress[field])
                    except json.JSONDecodeError:
                        progress[field] = [] if field == 'completed_levels' else {}
                else:
                    progress[field] = [] if field == 'completed_levels' else {}
            
            return progress
        return None

    @staticmethod
    def save_learning_goal(user_id: str, goal: str, description: str = None):
        """Save user's learning goal"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT OR REPLACE INTO user_learning_goals 
            (user_id, goal, description, created_at)
            VALUES (?, ?, ?, ?)
        ''', (user_id, goal, description, datetime.now()))
        
        conn.commit()
        conn.close()
    
    @staticmethod
    def save_topic_selection(user_id: str, topic: str, subtopics: List[str] = None):
        """Save user's topic selection"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT OR REPLACE INTO user_topic_selection 
            (user_id, topic, subtopics, selected_at)
            VALUES (?, ?, ?, ?)
        ''', (user_id, topic, json.dumps(subtopics or []), datetime.now()))
        
        conn.commit()
        conn.close()
    
    @staticmethod
    def save_topic_assessment(user_id: str, topic: str, question_id: str, answer: str, 
                            confidence_level: int, time_taken: float, score: float, 
                            level_determined: str, category: str):
        """Save topic assessment response"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO topic_assessments 
            (id, user_id, topic, question_id, answer, confidence_level, time_taken, 
             score, level_determined, category)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            str(uuid.uuid4()), user_id, topic, question_id, answer,
            confidence_level, time_taken, score, level_determined, category
        ))
        
        conn.commit()
        conn.close()
    
    @staticmethod
    def update_topic_progress(user_id: str, topic: str, level: str, assessment_score: float):
        """Update user's topic progress"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT OR REPLACE INTO user_topic_progress 
            (user_id, topic, current_level, assessment_score, last_assessed)
            VALUES (?, ?, ?, ?, ?)
        ''', (user_id, topic, level, assessment_score, datetime.now()))
        
        conn.commit()
        conn.close()
    
    @staticmethod
    def get_topic_progress(user_id: str, topic: str = None) -> Optional[Dict]:
        """Get user's topic progress"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        if topic:
            cursor.execute('''
                SELECT * FROM user_topic_progress 
                WHERE user_id = ? AND topic = ?
            ''', (user_id, topic))
        else:
            cursor.execute('''
                SELECT * FROM user_topic_progress 
                WHERE user_id = ? 
                ORDER BY last_assessed DESC
                LIMIT 1
            ''', (user_id,))
        
        row = cursor.fetchone()
        conn.close()
        
        if row:
            columns = [description[0] for description in cursor.description]
            return dict(zip(columns, row))
        return None
    
    @staticmethod
    def save_learning_preferences(user_id: str, duration_weeks: int, daily_time_minutes: int, 
                                learning_style: str = 'mixed', difficulty_preference: str = 'adaptive'):
        """Save user's learning preferences"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT OR REPLACE INTO user_learning_preferences 
            (user_id, duration_weeks, daily_time_minutes, learning_style, 
             difficulty_preference, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (user_id, duration_weeks, daily_time_minutes, learning_style, 
              difficulty_preference, datetime.now()))
        
        conn.commit()
        conn.close()
    
    @staticmethod
    def get_learning_preferences(user_id: str) -> Optional[Dict]:
        """Get user's learning preferences"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM user_learning_preferences WHERE user_id = ?
        ''', (user_id,))
        
        row = cursor.fetchone()
        conn.close()
        
        if row:
            columns = [description[0] for description in cursor.description]
            return dict(zip(columns, row))
        return None
    
    @staticmethod
    def save_course_milestone(user_id: str, course_id: str, week: int, milestone: str, 
                            deliverables: List[str], status: str = 'pending'):
        """Save course milestone"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO course_milestones 
            (id, user_id, course_id, week, milestone, deliverables, status)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            str(uuid.uuid4()), user_id, course_id, week, milestone,
            json.dumps(deliverables), status
        ))
        
        conn.commit()
        conn.close()
    
    @staticmethod
    def update_milestone_status(user_id: str, course_id: str, week: int, status: str):
        """Update milestone status"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            UPDATE course_milestones 
            SET status = ?, completed_at = ?
            WHERE user_id = ? AND course_id = ? AND week = ?
        ''', (status, datetime.now() if status == 'completed' else None, 
              user_id, course_id, week))
        
        conn.commit()
        conn.close()
    
    @staticmethod
    def save_daily_schedule(user_id: str, course_id: str, module_id: str, week: int, 
                          day: int, content: str, activities: List[str], duration_minutes: int):
        """Save daily schedule item"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO daily_schedule 
            (id, user_id, course_id, module_id, week, day, content, activities, 
             duration_minutes, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            str(uuid.uuid4()), user_id, course_id, module_id, week, day, 
            content, json.dumps(activities), duration_minutes, 'pending'
        ))
        
        conn.commit()
        conn.close()
    
    @staticmethod
    def update_daily_schedule_status(user_id: str, course_id: str, week: int, 
                                   day: int, status: str):
        """Update daily schedule status"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            UPDATE daily_schedule 
            SET status = ?, completed_at = ?
            WHERE user_id = ? AND course_id = ? AND week = ? AND day = ?
        ''', (status, datetime.now() if status == 'completed' else None,
              user_id, course_id, week, day))
        
        conn.commit()
        conn.close()
    
    @staticmethod
    def get_course_modules_with_progress(user_id: str, course_id: str) -> Dict:
        """Get course modules with user progress"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        # Get course info
        cursor.execute('SELECT * FROM courses WHERE id = ?', (course_id,))
        course_row = cursor.fetchone()
        
        if not course_row:
            conn.close()
            return None
        
        course_columns = [description[0] for description in cursor.description]
        course = dict(zip(course_columns, course_row))
        
        # Parse modules
        modules = json.loads(course['modules']) if course['modules'] else []
        
        # Get user progress for each module
        cursor.execute('''
            SELECT module_id, status, progress_percentage, time_spent, completion_date
            FROM user_progress 
            WHERE user_id = ? AND course_id = ?
        ''', (user_id, course_id))
        
        progress_data = {row[0]: {
            'status': row[1],
            'progress_percentage': row[2],
            'time_spent': row[3],
            'completion_date': row[4]
        } for row in cursor.fetchall()}
        
        # Get daily schedule
        cursor.execute('''
            SELECT module_id, week, day, content, activities, duration_minutes, status
            FROM daily_schedule 
            WHERE user_id = ? AND course_id = ?
            ORDER BY week, day
        ''', (user_id, course_id))
        
        schedule_data = cursor.fetchall()
        
        # Get weekly milestones
        cursor.execute('''
            SELECT week, milestone, deliverables, status
            FROM course_milestones 
            WHERE user_id = ? AND course_id = ?
            ORDER BY week
        ''', (user_id, course_id))
        
        milestones = [{
            'week': row[0],
            'milestone': row[1], 
            'deliverables': json.loads(row[2]) if row[2] else [],
            'status': row[3]
        } for row in cursor.fetchall()]
        
        conn.close()
        
        # Organize data by week
        weekly_schedule = {}
        for row in schedule_data:
            module_id, week, day, content, activities, duration, status = row
            if week not in weekly_schedule:
                weekly_schedule[week] = {}
            if day not in weekly_schedule[week]:
                weekly_schedule[week][day] = []
            
            weekly_schedule[week][day].append({
                'module_id': module_id,
                'content': content,
                'activities': json.loads(activities) if activities else [],
                'duration_minutes': duration,
                'status': status
            })
        
        # Add progress to modules
        for module in modules:
            module_id = module['id']
            module['progress'] = progress_data.get(module_id, {
                'status': 'not_started',
                'progress_percentage': 0,
                'time_spent': 0,
                'completion_date': None
            })
        
        return {
            "course_info": {
                "title": course['title'],
                "description": course['description'],
                "total_modules": len(modules),
                "estimated_duration": course['estimated_duration']
            },
            "modules": modules,
            "weekly_schedule": weekly_schedule,
            "milestones": milestones,
            "overall_progress": {
                "completed_modules": len([m for m in modules if progress_data.get(m['id'], {}).get('status') == 'completed']),
                "total_modules": len(modules),
                "completion_percentage": (len([m for m in modules if progress_data.get(m['id'], {}).get('status') == 'completed']) / len(modules) * 100) if modules else 0
            }
        }
    
    @staticmethod
    def update_module_progress(user_id: str, course_id: str, module_id: str, 
                             status: str, score: float = None, time_spent: float = None):
        """Update module progress"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        progress_percentage = 100.0 if status == 'completed' else 50.0 if status == 'in_progress' else 0.0
        
        cursor.execute('''
            INSERT OR REPLACE INTO user_progress 
            (id, user_id, course_id, module_id, content_type, status, 
             progress_percentage, time_spent, completion_date)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            str(uuid.uuid4()), user_id, course_id, module_id, 'module', status,
            progress_percentage, time_spent or 0, 
            datetime.now() if status == 'completed' else None
        ))
        
        conn.commit()
        conn.close()
    
    @staticmethod
    def get_user_dashboard_data(user_id: str) -> Dict:
        """Get comprehensive dashboard data for user"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        # Get current topic and level
        cursor.execute('''
            SELECT topic, current_level, assessment_score FROM user_topic_progress 
            WHERE user_id = ? ORDER BY last_assessed DESC LIMIT 1
        ''', (user_id,))
        
        topic_result = cursor.fetchone()
        current_topic = topic_result[0] if topic_result else None
        current_level = topic_result[1] if topic_result else None
        assessment_score = topic_result[2] if topic_result else 0
        
        # Get current course progress
        cursor.execute('''
            SELECT c.*, 
                   COUNT(up.id) as completed_modules,
                   (SELECT COUNT(*) FROM json_each(c.modules)) as total_modules
            FROM courses c
            LEFT JOIN user_progress up ON c.id = up.course_id AND up.user_id = ? AND up.status = 'completed'
            WHERE c.user_id = ?
            GROUP BY c.id
            ORDER BY c.created_at DESC
            LIMIT 1
        ''', (user_id, user_id))
        
        course_result = cursor.fetchone()
        
        # Get learning streak
        cursor.execute('''
            SELECT COUNT(DISTINCT DATE(completion_date)) as learning_days
            FROM user_progress 
            WHERE user_id = ? AND completion_date >= date('now', '-7 days')
        ''', (user_id,))
        
        learning_streak = cursor.fetchone()[0] if cursor.fetchone() else 0
        
        # Get total study time this week
        cursor.execute('''
            SELECT SUM(time_spent) as total_time FROM user_progress 
            WHERE user_id = ? AND completion_date >= date('now', '-7 days')
        ''', (user_id,))
        
        weekly_study_time = cursor.fetchone()[0] or 0
        
        # Get upcoming schedule
        cursor.execute('''
            SELECT ds.*, c.title as course_title
            FROM daily_schedule ds
            JOIN courses c ON ds.course_id = c.id
            WHERE ds.user_id = ? AND ds.status = 'pending'
            ORDER BY ds.week, ds.day
            LIMIT 7
        ''', (user_id,))
        
        upcoming_schedule = [{
            'week': row[4],
            'day': row[5], 
            'content': row[6],
            'activities': json.loads(row[7]) if row[7] else [],
            'duration_minutes': row[8],
            'course_title': row[10]
        } for row in cursor.fetchall()]
        
        # Get user profile
        cursor.execute('''
            SELECT name, total_xp, current_level FROM users u
            JOIN user_profiles up ON u.id = up.user_id
            WHERE u.id = ?
        ''', (user_id,))
        
        profile_result = cursor.fetchone()
        
        conn.close()
        
        return {
            "user_info": {
                "name": profile_result[0] if profile_result else 'User',
                "current_topic": current_topic,
                "current_level": current_level,
                "total_xp": profile_result[1] if profile_result else 0,
                "user_level": profile_result[2] if profile_result else 1
            },
            "current_progress": {
                "topic": current_topic,
                "level": current_level,
                "assessment_score": assessment_score,
                "completed_modules": course_result[12] if course_result else 0,
                "total_modules": course_result[13] if course_result else 0,
                "course_title": course_result[2] if course_result else None
            },
            "weekly_stats": {
                "learning_streak_days": learning_streak,
                "total_study_minutes": weekly_study_time / 60 if weekly_study_time else 0,
                "modules_completed": course_result[12] if course_result else 0
            },
            "upcoming_schedule": upcoming_schedule,
            "achievements": {
                "topics_started": 1 if current_topic else 0,
                "levels_completed": 1 if current_level in ['intermediate', 'advanced'] else 0,
                "consistency_score": min(learning_streak / 7 * 100, 100)
            }
        }
    
    @staticmethod
    def get_progress_history(user_id: str) -> Dict:
        """Get detailed progress history for analytics"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        # Get module completion history
        cursor.execute('''
            SELECT up.*, c.title as course_title
            FROM user_progress up
            JOIN courses c ON up.course_id = c.id
            WHERE up.user_id = ?
            ORDER BY up.completion_date DESC
        ''', (user_id,))
        
        progress_history = [{
            'module_id': row[3],
            'course_title': row[10],
            'status': row[6],
            'progress_percentage': row[7],
            'time_spent_minutes': row[8] / 60 if row[8] else 0,
            'completion_date': row[9]
        } for row in cursor.fetchall()]
        
        # Get assessment history  
        cursor.execute('''
            SELECT topic, current_level, assessment_score, last_assessed
            FROM user_topic_progress
            WHERE user_id = ?
            ORDER BY last_assessed DESC
        ''', (user_id,))
        
        assessment_history = [{
            'topic': row[0],
            'level': row[1], 
            'score': row[2],
            'date': row[3]
        } for row in cursor.fetchall()]
        
        conn.close()
        
        return {
            "progress_history": progress_history,
            "assessment_history": assessment_history,
            "summary": {
                "total_modules_completed": len([p for p in progress_history if p['status'] == 'completed']),
                "total_study_hours": sum([p['time_spent_minutes'] for p in progress_history]) / 60,
                "topics_assessed": len(assessment_history),
                "average_assessment_score": np.mean([a['score'] for a in assessment_history]) if assessment_history else 0
            }
        }
    
    @staticmethod
    def check_course_completion(user_id: str, course_id: str) -> Dict:
        """Check if course is completed and determine next level"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        # Get total modules in course
        cursor.execute('''
            SELECT modules FROM courses WHERE id = ?
        ''', (course_id,))
        
        course_result = cursor.fetchone()
        if not course_result:
            conn.close()
            return {"course_completed": False}
        
        modules = json.loads(course_result[0]) if course_result[0] else []
        total_modules = len(modules)
        
        # Get completed modules count
        cursor.execute('''
            SELECT COUNT(*) as completed_modules FROM user_progress 
            WHERE user_id = ? AND course_id = ? AND status = 'completed'
        ''', (user_id, course_id))
        
        completed_modules = cursor.fetchone()[0] or 0
        
        course_completed = completed_modules >= total_modules
        next_level = None
        
        if course_completed:
            # Get current topic and level
            cursor.execute('''
                SELECT topic, current_level FROM user_topic_progress 
                WHERE user_id = ? ORDER BY last_assessed DESC LIMIT 1
            ''', (user_id,))
            
            result = cursor.fetchone()
            if result:
                topic, current_level = result
                
                # Determine next level
                level_progression = {'basic': 'intermediate', 'intermediate': 'advanced', 'advanced': 'expert'}
                next_level = level_progression.get(current_level)
                
                if next_level:
                    # Update user's level
                    cursor.execute('''
                        UPDATE user_topic_progress 
                        SET current_level = ?, last_updated = ?
                        WHERE user_id = ? AND topic = ?
                    ''', (next_level, datetime.now(), user_id, topic))
        
        conn.commit()
        conn.close()
        
        return {
            "course_completed": course_completed,
            "completed_modules": completed_modules,
            "total_modules": total_modules,
            "next_level_unlocked": next_level
        }