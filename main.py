# Enhanced main.py with personalized learning flow
from fastapi import FastAPI, HTTPException, Depends, Body, Query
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
import uvicorn
import requests
from typing import List, Dict, Optional, Any, Tuple, Union
import json
import re
import os
import traceback
from code_executor import CodeExecutor
from models import PersonalizedCourse, LearningObjective, CourseModule, UserResponse, LEVEL_BASED_ASSESSMENT_QUESTIONS, LearningSession, SingleQuestionResponse, CodeChallenge, ChallengeSubmission, UserCreate
from database import init_database, update_database_schema, add_new_tables
from utility_functions import get_next_level, determine_user_starting_level
from helper_functions import calculate_learning_streak, calculate_weekly_activity, calculate_user_level, get_user_courses_progress, get_current_course_progress, get_recommended_courses, get_trending_courses, get_available_challenges, get_user_achievements, get_challenge_by_id
from improvement_functions import _calculate_improvement_trend, _find_optimal_session_length, _analyze_performance_patterns, _analyze_mistake_patterns, _predict_future_performance
import sys
print(sys.executable)
from twilio.rest import Client
from dotenv import load_dotenv

load_dotenv()

TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_WHATSAPP_NUMBER = os.getenv("TWILIO_PHONE_NUMBER")

DATABASE_PATH = "curriculum.db"
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

init_database()
update_database_schema()

app = FastAPI(title="Personalized AI/ML Learning Platform", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize clients
try:
    if os.getenv("GROQ_API_KEY"):
        groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        logger.info("Groq client initialized successfully")
    else:
        groq_client = None
        logger.info("GROQ_API_KEY not found, using Ollama only")
except Exception as e:
    logger.error(f"Failed to initialize Groq client: {e}")
    groq_client = None


MAX_RETRIES_PER_MODULE = 3
RETRY_COOLDOWN_HOURS = 24

def _set_user_current_module_db(conn, user_id: str, course_id: str, module_id: str, status: str = "in_progress"):
    cursor = conn.cursor()
    # Upsert user_progress for module
    cursor.execute('''
        INSERT OR REPLACE INTO user_progress (id, user_id, course_id, module_id, content_type, status, progress_percentage, last_accessed)
        VALUES (
            COALESCE((SELECT id FROM user_progress WHERE user_id = ? AND course_id = ? AND module_id = ?), ?),
            ?, ?, ?, ?, ?, ?, ?
        )
    ''', (
        user_id, course_id, module_id, str(uuid.uuid4()),  # COALESCE param
        user_id, course_id, module_id, "module", status, 0.0, datetime.now()
    ))
    return


async def ai_grade_open_ended_answer(question: str, expected_keywords: List[str], student_answer: str) -> Dict[str, Any]:
    """
    Uses curriculum_generator to grade open-ended answers.
    Returns a dict with {score_percentage, feedback}.
    """
    prompt = f"""
    You are an evaluator for a learning platform.
    Grade the following open-ended answer:
    
    Question: {question}
    Expected keywords/concepts: {expected_keywords}
    Student's answer: {student_answer}
    
    Provide:
    - score_percentage: integer (0-100)
    - feedback: short text explaining strengths & weaknesses
    
    Return only valid JSON: {{"score_percentage": 85, "feedback": "..." }}
    """
    ai_resp = await curriculum_generator.generate_completion_with_fallback(prompt)
    result = curriculum_generator.extract_json_from_response(ai_resp)
    return result


def _maybe_parse_json(ai_text: str, fallback_data):
    """
    Try to parse the largest JSON object/array from ai_text.
    Removes markdown code fences and picks the largest valid JSON block.
    Falls back to fallback_data if parsing fails.
    """
    if not isinstance(fallback_data, (dict, list)):
        return ai_text  # No parsing needed if fallback is not structured

    try:
        cleaned = re.sub(r"```(?:json)?", "", ai_text, flags=re.IGNORECASE).strip()

        json_patterns = [
            r'(\{.*\})',   
            r'(\[.*\])'    
        ]
        matches = []
        for pattern in json_patterns:
            matches.extend(re.findall(pattern, cleaned, re.DOTALL))

        if matches:
            largest = max(matches, key=len).strip()
            return json.loads(largest)
        return json.loads(cleaned)

    except Exception as e:
        logging.warning(f"Failed to parse AI output as JSON: {e}")
        return fallback_data

async def ai_or_fallback(prompt: str, fallback_data, parse_json: bool = True, timeout: int = 120):
    """
    Try Groq -> Ollama -> fallback_data.
    Returns a dict: { "provider": "groq"|"ollama"|"fallback", "data": <parsed-or-raw>, "raw": <raw_text_or_none>, "error": <optional error> }
    """
    try:
        if curriculum_generator.groq_client:
            logger.info("ai_or_fallback: attempting Groq...")
            try:
                resp = curriculum_generator.groq_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model="llama3-70b-8192",
                    temperature=0.6,
                    max_tokens=4000
                )
                ai_text = getattr(resp.choices[0].message, "content", "") if hasattr(resp, "choices") else str(resp)
                ai_text = (ai_text or "").strip()
                if ai_text:
                    logger.info("ai_or_fallback: Groq returned a non-empty response")
                    data = _maybe_parse_json(ai_text, fallback_data) if parse_json else ai_text
                    return {"provider": "groq", "data": data, "raw": ai_text}
            except Exception as e:
                logger.warning(f"ai_or_fallback: Groq call failed: {e}")
                logger.debug(traceback.format_exc())
    except Exception as e:
        logger.error(f"ai_or_fallback: unexpected Groq check error: {e}")
        logger.debug(traceback.format_exc())

    # Try Ollama
    try:
        logger.info("ai_or_fallback: attempting Ollama...")
        try:
            ai_text = await curriculum_generator.ollama_client.generate_completion(prompt, max_tokens=4000, temperature=0.6)
            ai_text = (ai_text or "").strip()
            if ai_text:
                logger.info("ai_or_fallback: Ollama returned a non-empty response")
                data = _maybe_parse_json(ai_text, fallback_data) if parse_json else ai_text
                return {"provider": "ollama", "data": data, "raw": ai_text}
        except Exception as e:
            logger.warning(f"ai_or_fallback: Ollama call failed: {e}")
            logger.debug(traceback.format_exc())
    except Exception as e:
        logger.error(f"ai_or_fallback: unexpected Ollama check error: {e}")
        logger.debug(traceback.format_exc())

    # Both failed -> return fallback
    logger.info("ai_or_fallback: both Groq and Ollama failed or returned empty results; returning fallback")
    return {"provider": "fallback", "data": fallback_data, "raw": None}



# New Models for Enhanced Flow
class LearningGoal(BaseModel):
    user_id: str
    goal: str  # e.g., "career advancement", "academic", "hobby"
    description: Optional[str] = None

class TopicSelection(BaseModel):
    user_id: str
    topic: str  # e.g., "linear_regression", "classification", "neural_networks"
    subtopics: Optional[List[str]] = []

class TopicAssessmentResponse(BaseModel):
    user_id: str
    topic: str
    question_id: str
    answer: str
    confidence_level: int  # 1-5
    time_taken: float  # seconds

class LearningPreferences(BaseModel):
    user_id: str
    duration_weeks: int  # How many weeks they want to study
    daily_time_minutes: int  # How many minutes per day
    learning_style: Optional[str] = "mixed"  # visual, auditory, reading, kinesthetic, mixed
    difficulty_preference: Optional[str] = "adaptive"  # easy, moderate, challenging, adaptive

class ModuleCompletion(BaseModel):
    user_id: str
    course_id: str
    module_id: str
    completion_status: str  # "completed", "in_progress", "skipped"
    score: Optional[float] = None
    time_spent: Optional[float] = None

# Topic-specific assessment questions
TOPIC_ASSESSMENT_QUESTIONS = {
    "linear_regression": {
        "questions": [
            {
                "id": "lr_q1",
                "question": "What is the main goal of linear regression?",
                "type": "open_ended",
                "difficulty": 2,
                "expected_keywords": ["predict", "relationship", "continuous", "dependent variable"],
                "category": "fundamentals"
            },
            {
                "id": "lr_q2", 
                "question": "Explain the difference between simple and multiple linear regression.",
                "type": "open_ended",
                "difficulty": 3,
                "expected_keywords": ["one variable", "multiple variables", "predictor", "independent"],
                "category": "concepts"
            },
            {
                "id": "lr_q3",
                "question": "What does the coefficient (slope) represent in a linear regression equation?",
                "type": "open_ended", 
                "difficulty": 3,
                "expected_keywords": ["change", "unit increase", "dependent variable", "rate"],
                "category": "interpretation"
            },
            {
                "id": "lr_q4",
                "question": "How would you evaluate if your linear regression model is performing well?",
                "type": "open_ended",
                "difficulty": 4,
                "expected_keywords": ["R-squared", "RMSE", "residuals", "validation", "metrics"],
                "category": "evaluation"
            },
            {
                "id": "lr_q5",
                "question": "What are some assumptions of linear regression and why are they important?",
                "type": "open_ended",
                "difficulty": 4,
                "expected_keywords": ["linearity", "independence", "homoscedasticity", "normality"],
                "category": "advanced"
            }
        ]
    },
    "classification": {
        "questions": [
            {
                "id": "cls_q1",
                "question": "What is the main difference between classification and regression?",
                "type": "open_ended",
                "difficulty": 2,
                "expected_keywords": ["categorical", "discrete", "classes", "continuous"],
                "category": "fundamentals"
            },
            {
                "id": "cls_q2",
                "question": "Explain what logistic regression is and when you would use it.",
                "type": "open_ended", 
                "difficulty": 3,
                "expected_keywords": ["binary", "probability", "sigmoid", "classification"],
                "category": "concepts"
            },
            {
                "id": "cls_q3",
                "question": "What is the difference between precision and recall?",
                "type": "open_ended",
                "difficulty": 4,
                "expected_keywords": ["true positive", "false positive", "false negative", "relevant"],
                "category": "evaluation"
            },
            {
                "id": "cls_q4",
                "question": "Describe how a decision tree makes classifications.",
                "type": "open_ended",
                "difficulty": 3,
                "expected_keywords": ["splits", "features", "nodes", "leaves", "criteria"],
                "category": "algorithms"
            },
            {
                "id": "cls_q5",
                "question": "What is cross-validation and why is it important in classification?",
                "type": "open_ended",
                "difficulty": 4,
                "expected_keywords": ["overfitting", "generalization", "training", "testing", "folds"],
                "category": "validation"
            }
        ]
    },
    "neural_networks": {
        "questions": [
            {
                "id": "nn_q1",
                "question": "What is a neural network and how does it mimic the brain?",
                "type": "open_ended",
                "difficulty": 2,
                "expected_keywords": ["neurons", "connections", "weights", "activation"],
                "category": "fundamentals"
            },
            {
                "id": "nn_q2",
                "question": "Explain what backpropagation is and why it's important.",
                "type": "open_ended",
                "difficulty": 4,
                "expected_keywords": ["gradient", "error", "weights", "learning", "backward"],
                "category": "algorithms"
            },
            {
                "id": "nn_q3", 
                "question": "What are activation functions and name a few examples?",
                "type": "open_ended",
                "difficulty": 3,
                "expected_keywords": ["sigmoid", "relu", "tanh", "non-linear", "output"],
                "category": "concepts"
            },
            {
                "id": "nn_q4",
                "question": "What is the vanishing gradient problem?",
                "type": "open_ended",
                "difficulty": 5,
                "expected_keywords": ["gradients", "layers", "deep", "training", "learning"],
                "category": "advanced"
            },
            {
                "id": "nn_q5",
                "question": "How do you prevent overfitting in neural networks?",
                "type": "open_ended",
                "difficulty": 4,
                "expected_keywords": ["dropout", "regularization", "validation", "early stopping"],
                "category": "optimization"
            }
        ]
    }
}

# Initialize managers
rl_agent = AdvancedCurriculumRLAgent()
db_manager = DatabaseManager()

class OllamaClient:
    def __init__(self, base_url: str = OLLAMA_BASE_URL, model: str = OLLAMA_MODEL):
        self.base_url = base_url
        self.model = model
    
    async def generate_completion(self, prompt: str, max_tokens: int = 4000, temperature: float = 0.6) -> str:
        """Generate completion using Ollama API"""
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens
                    }
                },
                timeout=120
            )
            
            if response.status_code == 200:
                result = response.json()
                return result.get("response", "").strip()
            else:
                logger.error(f"Ollama API error: {response.status_code}")
                raise Exception(f"Ollama API failed with status {response.status_code}")
                    
        except requests.exceptions.RequestException as e:
            logger.error(f"Ollama connection error: {e}")
            raise Exception(f"Ollama connection failed: {e}")
        except Exception as e:
            logger.error(f"Ollama generation error: {e}")
            raise Exception(f"Ollama error: {e}")

ollama_client = OllamaClient()

class EnhancedCurriculumGenerator:
    def __init__(self):
        self.groq_client = groq_client
        self.ollama_client = ollama_client
        self.rl_agent = rl_agent
    
    async def generate_completion_with_fallback(self, prompt: str, max_tokens: int = 4000, temperature: float = 0.6) -> str:
        """Generate completion with Groq primary, Ollama fallback"""
        
        # Try Groq first
        if self.groq_client:
            try:
                response = self.groq_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model="llama3-70b-8192",
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                
                result = response.choices[0].message.content
                if result and result.strip():
                    logger.info("Successfully generated completion using Groq")
                    return result.strip()
                    
            except Exception as e:
                logger.warning(f"Groq API failed: {e}, falling back to Ollama")
        
        # Fall back to Ollama
        try:
            result = await self.ollama_client.generate_completion(prompt, max_tokens, temperature)
            logger.info("Successfully generated completion using Ollama")
            return result
                        
        except Exception as e:
            logger.error(f"Both Groq and Ollama failed: {e}")
            raise HTTPException(status_code=503, detail="All AI services unavailable")
    
    def extract_json_from_response(self, response_text: str):
        import re, json

        try:
            # Remove markdown code fences if present
            clean_text = re.sub(r"```(?:json)?", "", response_text)
            clean_text = clean_text.replace("```", "").strip()

            # Find the first JSON object in the string
            match = re.search(r"\{[\s\S]*\}", clean_text)
            if not match:
                raise ValueError("No valid JSON found in AI response")

            json_str = match.group(0).strip()

            return json.loads(json_str)

        except json.JSONDecodeError as e:
            raise ValueError(f"No valid JSON found in AI response: {e}")
    
    async def evaluate_topic_assessment(self, user_id: str, topic: str, responses: List[TopicAssessmentResponse]) -> Dict:
        """Evaluate topic-specific assessment and determine user level"""
        
        topic_questions = TOPIC_ASSESSMENT_QUESTIONS.get(topic, {}).get("questions", [])
        if not topic_questions:
            raise HTTPException(status_code=400, detail=f"Topic {topic} not supported")
        
        total_score = 0
        detailed_evaluation = []
        
        for response in responses:
            question_data = next((q for q in topic_questions if q["id"] == response.question_id), None)
            if not question_data:
                continue
            
            # Evaluate answer
            expected_keywords = question_data.get("expected_keywords", [])
            answer_lower = response.answer.lower()
            keyword_matches = sum(1 for keyword in expected_keywords if keyword.lower() in answer_lower)
            keyword_score = keyword_matches / len(expected_keywords) if expected_keywords else 0.5
            
            # Factor in confidence and time
            confidence_normalized = response.confidence_level / 5.0
            time_factor = max(0.1, min(1.0, 60 / max(response.time_taken, 10)))  # Optimal around 60 seconds
            
            question_score = (keyword_score * 0.6 + confidence_normalized * 0.2 + time_factor * 0.2)
            total_score += question_score
            
            detailed_evaluation.append({
                "question_id": response.question_id,
                "score": question_score,
                "keyword_matches": keyword_matches,
                "total_keywords": len(expected_keywords),
                "category": question_data.get("category"),
                "difficulty": question_data.get("difficulty")
            })
        
        # Calculate overall performance
        avg_score = total_score / len(responses) if responses else 0
        
        # Determine level based on score
        if avg_score >= 0.8:
            level = "advanced"
        elif avg_score >= 0.6:
            level = "intermediate" 
        else:
            level = "basic"
        
        # Save assessment results
        self.save_topic_assessment(user_id, topic, responses, detailed_evaluation, level, avg_score)
        
        return {
            "topic": topic,
            "level_determined": level,
            "overall_score": avg_score,
            "detailed_evaluation": detailed_evaluation,
            "strengths": [eval["category"] for eval in detailed_evaluation if eval["score"] > 0.7],
            "weaknesses": [eval["category"] for eval in detailed_evaluation if eval["score"] < 0.5],
            "recommendation": self.get_level_recommendation(level, avg_score)
        }
    
    def save_topic_assessment(self, user_id: str, topic: str, responses: List[TopicAssessmentResponse], 
                            evaluation: List[Dict], level: str, score: float):
        """Save topic assessment to database"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        # Save each response
        for response, eval_data in zip(responses, evaluation):
            cursor.execute('''
                INSERT INTO topic_assessments 
                (id, user_id, topic, question_id, answer, confidence_level, time_taken, 
                 score, level_determined, category)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                str(uuid.uuid4()), user_id, topic, response.question_id, response.answer,
                response.confidence_level, response.time_taken, eval_data["score"], 
                level, eval_data["category"]
            ))
        
        # Update user's current topic and level
        cursor.execute('''
            INSERT OR REPLACE INTO user_topic_progress 
            (user_id, topic, current_level, assessment_score, last_assessed)
            VALUES (?, ?, ?, ?, ?)
        ''', (user_id, topic, level, score, datetime.now()))
        
        conn.commit()
        conn.close()
    
    def get_level_recommendation(self, level: str, score: float) -> str:
        """Get recommendation based on level"""
        if level == "basic":
            return "Start with fundamental concepts and build a strong foundation."
        elif level == "intermediate":
            return "You have good basics! Focus on practical applications and advanced concepts."
        else:
            return "Excellent knowledge! Dive into cutting-edge topics and real-world projects."
    
    async def generate_personalized_course_modules(self, user_id: str, topic: str, 
                                                 level: str, preferences: LearningPreferences) -> PersonalizedCourse:
        """Generate course modules based on user assessment and preferences"""
        
        user_profile = db_manager.get_user_profile(user_id)
        if not user_profile:
            raise HTTPException(status_code=404, detail="User not found")
        
        # Calculate total hours available
        total_hours = (preferences.duration_weeks * 7 * preferences.daily_time_minutes) / 60
        
        prompt = f"""
        Create a comprehensive {level}-level course for {topic} with the following specifications:
        
        USER CONTEXT:
        - Knowledge Level: {level}
        - Total Duration: {preferences.duration_weeks} weeks
        - Daily Study Time: {preferences.daily_time_minutes} minutes
        - Total Available Hours: {total_hours:.1f}
        - Learning Style: {preferences.learning_style}
        - Difficulty Preference: {preferences.difficulty_preference}
        
        COURSE REQUIREMENTS:
        1. Create 6-8 modules that fit within {total_hours:.1f} hours total
        2. Each module should be completable in {preferences.daily_time_minutes * 2}-{preferences.daily_time_minutes * 4} minutes (2-4 daily sessions)
        3. Progressive difficulty starting from {level} level
        4. Include theoretical content, practical exercises, and projects
        5. Weekly milestones and assessments
        
        Generate response in this JSON format:
        {{
            "course_title": "Mastering {topic.title().replace('_', ' ')} - {level.title()} Level",
            "course_description": "Comprehensive course description",
            "total_duration_hours": {total_hours},
            "duration_weeks": {preferences.duration_weeks},
            "daily_minutes": {preferences.daily_time_minutes},
            "level": "{level}",
            "modules": [
                {{
                    "id": "module_1",
                    "title": "Module Title",
                    "description": "Detailed module description",
                    "week": 1,
                    "difficulty_level": 3,
                    "estimated_hours": 2.5,
                    "daily_breakdown": [
                        {{
                            "day": 1,
                            "content": "Day 1 learning content",
                            "activities": ["reading", "practice"],
                            "duration_minutes": {preferences.daily_time_minutes}
                        }}
                    ],
                    "learning_objectives": [
                        "Specific objective 1",
                        "Specific objective 2"
                    ],
                    "content_sections": [
                        {{
                            "section_title": "Section Title",
                            "content_type": "theory",
                            "content": "Detailed content here...",
                            "duration_minutes": 15
                        }}
                    ],
                    "exercises": [
                        {{
                            "exercise_id": "ex_1",
                            "title": "Exercise Title", 
                            "type": "coding",
                            "description": "Exercise description",
                            "difficulty": 3,
                            "estimated_time": 20
                        }}
                    ],
                    "assessment": {{
                        "type": "quiz",
                        "questions_count": 5,
                        "passing_score": 0.7
                    }}
                }}
            ],
            "weekly_milestones": [
                {{
                    "week": 1,
                    "milestone": "Foundation concepts mastered",
                    "deliverables": ["Complete Module 1", "Basic exercises"]
                }}
            ],
            "final_project": {{
                "title": "Capstone Project",
                "description": "Final project description",
                "requirements": ["Requirement 1", "Requirement 2"],
                "estimated_hours": 4
            }}
        }}
        
        Return ONLY valid JSON without markdown formatting.
        """
        
        try:
            response_text = await self.generate_completion_with_fallback(prompt, max_tokens=6000, temperature=0.6)
            course_data = self.extract_json_from_response(response_text)
            
            # Convert to PersonalizedCourse model
            course = self.build_personalized_course(course_data, user_id, topic, level)
            
            # Save to database
            db_manager.save_course(course)
            self.save_course_schedule(user_id, course.course_id, course_data)
            
            return course
            
        except Exception as e:
            logger.error(f"Error generating personalized course: {e}")
            raise HTTPException(status_code=500, detail="Failed to generate course")
    
    def build_personalized_course(self, course_data: Dict, user_id: str, topic: str, level: str) -> PersonalizedCourse:
        """Build PersonalizedCourse from course data"""
        
        modules = []
        for i, mod_data in enumerate(course_data.get('modules', [])):
            # Convert to LearningObjective format
            objectives = [
                LearningObjective(
                    id=f"obj_{i}_{j}",
                    title=obj,
                    description=obj,
                    difficulty_level=mod_data.get('difficulty_level', 3),
                    prerequisites=[],
                    estimated_time=float(mod_data.get('estimated_hours', 2)) / len(mod_data.get('learning_objectives', [1])),
                    cognitive_load=float(mod_data.get('difficulty_level', 3))
                ) for j, obj in enumerate(mod_data.get('learning_objectives', []))
            ]
            
            # Build content from sections
            content_parts = []
            for section in mod_data.get('content_sections', []):
                content_parts.append(f"## {section.get('section_title', 'Section')}\n\n")
                content_parts.append(section.get('content', ''))
                content_parts.append("\n\n")
            
            # Add daily breakdown to content
            content_parts.append("### Daily Schedule\n\n")
            for day_data in mod_data.get('daily_breakdown', []):
                content_parts.append(f"**Day {day_data.get('day')}:** {day_data.get('content')}\n")
                content_parts.append(f"Activities: {', '.join(day_data.get('activities', []))}\n")
                content_parts.append(f"Duration: {day_data.get('duration_minutes')} minutes\n\n")
            
            module = CourseModule(
                id=mod_data['id'],
                title=mod_data['title'],
                description=mod_data['description'],
                objectives=objectives,
                content=''.join(content_parts),
                exercises=mod_data.get('exercises', []),
                difficulty_level=mod_data['difficulty_level'],
                estimated_time=float(mod_data.get('estimated_hours', 2)),
                prerequisite_modules=[]
            )
            modules.append(module)
        
        course = PersonalizedCourse(
            user_id=user_id,
            course_id=str(uuid.uuid4()),
            title=course_data['course_title'],
            description=course_data['course_description'],
            modules=modules,
            estimated_duration=float(course_data.get('total_duration_hours', 10)),
            difficulty_progression=[mod.difficulty_level for mod in modules],
            adaptive_parameters={
                "topic": topic,
                "level": level,
                "duration_weeks": course_data.get('duration_weeks', 4),
                "daily_minutes": course_data.get('daily_minutes', 30)
            }
        )
        
        return course
    
    def save_course_schedule(self, user_id: str, course_id: str, course_data: Dict):
        """Save detailed course schedule to database"""
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        # Save weekly milestones
        for milestone in course_data.get('weekly_milestones', []):
            cursor.execute('''
                INSERT INTO course_milestones 
                (id, user_id, course_id, week, milestone, deliverables, status)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                str(uuid.uuid4()), user_id, course_id, milestone.get('week'),
                milestone.get('milestone'), json.dumps(milestone.get('deliverables', [])), 
                'pending'
            ))
        
        # Save daily schedule
        for module_data in course_data.get('modules', []):
            for day_data in module_data.get('daily_breakdown', []):
                cursor.execute('''
                    INSERT INTO daily_schedule 
                    (id, user_id, course_id, module_id, week, day, content, activities, 
                     duration_minutes, status)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    str(uuid.uuid4()), user_id, course_id, module_data['id'],
                    module_data.get('week', 1), day_data.get('day'), day_data.get('content'),
                    json.dumps(day_data.get('activities', [])), day_data.get('duration_minutes'),
                    'pending'
                ))
        
        conn.commit()
        conn.close()

curriculum_generator = EnhancedCurriculumGenerator()

# API Endpoints

@app.get("/")
async def root():
    return {
        "message": "Personalized AI/ML Learning Platform", 
        "version": "3.0.0",
        "features": [
            "Goal-based learning paths",
            "Topic-specific assessments", 
            "Personalized course generation",
            "Progress tracking",
            "Daily/weekly scheduling",
            "Adaptive difficulty"
        ]
    }

@app.post("/users/login-or-register")
async def login_or_register(user_data: UserCreate):
    """Login existing user or register new user"""
    try:
        logger.info(f"Processing login/register for phone: {user_data.phone_number}")
        
        # Check if user exists
        existing_user = db_manager.get_user_by_phone(user_data.phone_number)
        
        if existing_user:
            logger.info(f"Existing user found: {existing_user.get('id')}")
            # Update last_active
            db_manager.update_user_profile(existing_user['id'], {
                'last_active': datetime.now()
            })
            return {
                "success": True,
                "user_id": existing_user['id'],
                "name": existing_user.get('name', 'User'),
                "message": "User logged in successfully",
                "is_new_user": False
            }
        else:
            logger.info("Creating new user")
            # Create new user
            user_id = db_manager.create_user(
                user_data.phone_number, 
                user_data.name, 
                user_data.email
            )
            logger.info(f"New user created: {user_id}")
            return {
                "success": True,
                "user_id": user_id,
                "name": user_data.name or 'User',
                "message": "New user created successfully",
                "is_new_user": True
            }
            
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        logger.error(f"Error in login/register: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to process user: {str(e)}")
    


twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)

class AccountabilityMessage(BaseModel):
    phone_number: str
    qualification: str

import pywhatkit as kit
from datetime import datetime, timedelta

@app.post("/send-accountability-report")
async def send_accountability_report(data: AccountabilityMessage):
    try:
        # Fetch from DB (same as your existing code) ...
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT id, name FROM users WHERE phone_number = ?", (data.phone_number,))
        user = cursor.fetchone()
        if not user:
            raise HTTPException(status_code=404, detail="User not found")
        user_id, name = user

        cursor.execute("""
            SELECT learning_streak, total_xp FROM user_profiles WHERE user_id = ?
        """, (user_id,))
        streak, total_xp = cursor.fetchone() or (0, 0)

        cursor.execute("""
            SELECT COUNT(*) FROM user_progress
            WHERE user_id = ? AND status = 'completed' AND DATE(completion_date) = DATE('now')
        """, (user_id,))
        activities_today = cursor.fetchone()[0]
        conn.close()

        # AI feedback
        prompt = f"""
        The user {name} with qualification {data.qualification} had {activities_today} activities today,
        streak: {streak}, total XP: {total_xp}.
        Describe in 2-3 sentences if they did great, average, or poorly today.
        """
        ai_result = await ai_or_fallback(prompt, fallback_data="No performance data available", parse_json=False)
        performance_feedback = ai_result["data"]

        message_body = f"""
📊 Daily Report for {name} ({data.qualification})
----------------------------------------
Activities Today: {activities_today}
Current Streak: {streak} days
Total XP: {total_xp}
AI Feedback: {performance_feedback}
"""

        # Send via free WhatsApp automation
        now = datetime.now()
        send_time = now + timedelta(minutes=1)  # schedule 1 min ahead
        kit.sendwhatmsg(f"+91{data.phone_number}", message_body.strip(),
                        send_time.hour, send_time.minute, wait_time=20, tab_close=True)

        return {"success": True, "message": "Report sent via WhatsApp Web automation"}

    except Exception as e:
        logger.error(f"Error sending accountability report: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

    
@app.post("/admin/reset-database")
async def reset_database():
    """Reset database for testing (ADMIN ONLY)"""
    try:
        # Reinitialize database
        init_database()
        update_database_schema()
        add_new_tables()
        
        return {
            "success": True,
            "message": "Database reset successfully"
        }
    except Exception as e:
        logger.error(f"Error resetting database: {e}")
        raise HTTPException(status_code=500, detail="Failed to reset database")



@app.post("/learning/set-goal")
async def set_learning_goal(goal_data: LearningGoal):
    """Set user's learning goal"""
    try:
        # First, verify the user exists
        user_profile = db_manager.get_user_profile(goal_data.user_id)
        if not user_profile:
            logger.error(f"User not found: {goal_data.user_id}")
            raise HTTPException(status_code=404, detail="User not found")
        
        # Use the DatabaseManager method instead of direct SQL
        db_manager.save_learning_goal(
            goal_data.user_id, 
            goal_data.goal, 
            goal_data.description
        )
        
        # Also update user profile with goal (optional - adds to profile as well)
        current_goals = user_profile.get("learning_goals", [])
        if goal_data.goal not in current_goals:
            current_goals.append(goal_data.goal)
            db_manager.update_user_profile(goal_data.user_id, {
                "learning_goals": current_goals
            })
        
        logger.info(f"Successfully saved learning goal for user {goal_data.user_id}: {goal_data.goal}")
        
        return {
            "success": True,
            "message": "Learning goal set successfully",
            "goal": goal_data.goal,
            "user_id": goal_data.user_id
        }
        
    except HTTPException:
        # Re-raise HTTP exceptions (like 404)
        raise
    except Exception as e:
        # Log the actual error for debugging
        logger.error(f"Error setting learning goal for user {goal_data.user_id}: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to set learning goal: {str(e)}")

@app.get("/access-course")
async def access_course(course_id: str = Query(...)):
    """
    Retrieve the full stored course JSON (including all modules) from the DB.
    """
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, title, description, estimated_duration, difficulty_progression, modules, created_at FROM courses WHERE id = ?",
            (course_id,)
        )
        course_row = cursor.fetchone()
        conn.close()

        if not course_row:
            raise HTTPException(status_code=404, detail="Course not found")

        # Unpack course
        (
            cid, title, description, estimated_duration,
            difficulty_progression, modules_json, created_at
        ) = course_row

        # Parse modules JSON
        try:
            modules = json.loads(modules_json)
        except json.JSONDecodeError:
            raise HTTPException(status_code=500, detail="Invalid stored course data")

        return {
            "course_id": cid,
            "title": title,
            "description": description,
            "estimated_duration": estimated_duration,
            "difficulty_progression": json.loads(difficulty_progression),
            "modules_count": len(modules),
            "modules": modules,
            "created_at": created_at
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error accessing course: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# Also, let's add a debug endpoint to check table structure:
@app.get("/admin/debug-tables")
async def debug_tables():
    """Debug endpoint to check table structure"""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        # Check if user_learning_goals table exists
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='user_learning_goals'")
        table_exists = cursor.fetchone() is not None
        
        table_info = {}
        if table_exists:
            # Get table structure
            cursor.execute("PRAGMA table_info(user_learning_goals)")
            columns = cursor.fetchall()
            table_info = {
                "exists": True,
                "columns": [{"name": col[1], "type": col[2], "not_null": col[3], "default": col[4], "pk": col[5]} for col in columns]
            }
        else:
            table_info = {"exists": False}
        
        # Check if users table exists and has the user
        cursor.execute("SELECT COUNT(*) FROM users")
        user_count = cursor.fetchone()[0]
        
        conn.close()
        
        return {
            "user_learning_goals_table": table_info,
            "total_users": user_count,
            "database_path": DATABASE_PATH
        }
        
    except Exception as e:
        logger.error(f"Error in debug tables: {e}")
        return {"error": str(e)}


# Enhanced database initialization - add this to your database.py file
def ensure_table_exists():
    """Ensure user_learning_goals table exists with proper structure"""
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    
    try:
        # Check if table exists
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='user_learning_goals'")
        if not cursor.fetchone():
            logger.info("Creating user_learning_goals table...")
            cursor.execute('''
                CREATE TABLE user_learning_goals (
                    user_id TEXT NOT NULL,
                    goal TEXT NOT NULL,
                    description TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (user_id),
                    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                )
            ''')
            logger.info("user_learning_goals table created successfully")
        
        # Verify table structure
        cursor.execute("PRAGMA table_info(user_learning_goals)")
        columns = [row[1] for row in cursor.fetchall()]
        required_columns = ['user_id', 'goal', 'description', 'created_at']
        
        for col in required_columns:
            if col not in columns:
                logger.warning(f"Missing column {col} in user_learning_goals table")
        
        conn.commit()
        
    except Exception as e:
        logger.error(f"Error ensuring table exists: {e}")
        conn.rollback()
        raise
    finally:
        conn.close()


# Add this enhanced save_learning_goal method to your DatabaseManager class:
@staticmethod
def save_learning_goal(user_id: str, goal: str, description: str = None):
    """Save user's learning goal with better error handling"""
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    
    try:
        # First verify user exists
        cursor.execute('SELECT id FROM users WHERE id = ?', (user_id,))
        if not cursor.fetchone():
            raise ValueError(f"User with id {user_id} does not exist")
        
        # Insert or replace learning goal
        cursor.execute('''
            INSERT OR REPLACE INTO user_learning_goals 
            (user_id, goal, description, created_at)
            VALUES (?, ?, ?, ?)
        ''', (user_id, goal, description, datetime.now()))
        
        conn.commit()
        logger.info(f"Successfully saved learning goal for user {user_id}")
        
    except sqlite3.Error as e:
        logger.error(f"Database error saving learning goal: {e}")
        conn.rollback()
        raise
    except Exception as e:
        logger.error(f"Error saving learning goal: {e}")
        conn.rollback()
        raise
    finally:
        conn.close()

# 1. FIRST - Add missing model to main.py (add this with your other models at the top)

class TopicSelection(BaseModel):
    user_id: str
    topic: str  # e.g., "linear_regression", "classification", "neural_networks"
    subtopics: Optional[List[str]] = []

# 2. REPLACE your current /learning/select-topic endpoint in main.py with this:

@app.post("/learning/select-topic")
async def select_topic(topic_data: TopicSelection):
    """Select learning topic and get assessment questions dynamically if needed"""
    try:
        # Validate user exists
        user_profile = db_manager.get_user_profile(topic_data.user_id)
        if not user_profile:
            raise HTTPException(status_code=404, detail="User not found")

        topic = topic_data.topic.strip().lower()

        # Save topic selection in DB
        db_manager.save_topic_selection(
            topic_data.user_id,
            topic,
            topic_data.subtopics
        )

        # If topic not in predefined list, generate 5 questions dynamically
        if topic not in TOPIC_ASSESSMENT_QUESTIONS:
            prompt = f"""
            Create exactly 5 assessment questions for the topic '{topic}'.
            Each question must include:
            - id: short unique id
            - question: open-ended question text
            - type: "open_ended"
            - difficulty: integer from 1 to 5
            - expected_keywords: list of keywords expected in the answer
            - category: one of ["fundamentals","concepts","interpretation","evaluation","advanced"]

            Return only valid JSON:
            {{
                "questions": [ {{ "id": "...", "question": "...", "type": "open_ended",
                                   "difficulty": 3, "expected_keywords": ["..."],
                                   "category": "concepts" }} ]
            }}
            """
            ai_response = await curriculum_generator.generate_completion_with_fallback(prompt)
            try:
                questions_data = curriculum_generator.extract_json_from_response(ai_response)
                TOPIC_ASSESSMENT_QUESTIONS[topic] = questions_data
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Failed to parse AI questions: {e}")

        # Store a "course selection" in DB for this topic
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO courses (id, user_id, title, description, estimated_duration, difficulty_progression, modules)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            str(uuid.uuid4()),
            topic_data.user_id,
            topic.replace("_", " ").title(),
            f"Learning course for {topic.replace('_', ' ')}",
            None,
            json.dumps([]),
            json.dumps([])
        ))
        conn.commit()
        conn.close()

        # Get the final questions
        questions = TOPIC_ASSESSMENT_QUESTIONS[topic]["questions"]

        return {
            "success": True,
            "topic": topic,
            "message": f"Topic '{topic}' selected successfully. Please complete the assessment.",
            "assessment_questions": questions,
            "total_questions": len(questions),
            "instructions": "Answer all questions to determine your skill level in this topic."
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in select_topic: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to select topic: {str(e)}")

# 3. ADD this enhanced method to your DatabaseManager class in database_manager.py:

@staticmethod
def save_topic_selection(user_id: str, topic: str, subtopics: List[str] = None):
    """Save user's topic selection with better error handling"""
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    
    try:
        # Verify user exists first
        cursor.execute('SELECT id FROM users WHERE id = ?', (user_id,))
        if not cursor.fetchone():
            raise ValueError(f"User with id {user_id} does not exist")
        
        # Ensure table exists
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_topic_selection (
                user_id TEXT PRIMARY KEY,
                topic TEXT NOT NULL,
                subtopics TEXT,
                selected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''')
        
        # Save topic selection
        cursor.execute('''
            INSERT OR REPLACE INTO user_topic_selection 
            (user_id, topic, subtopics, selected_at)
            VALUES (?, ?, ?, ?)
        ''', (user_id, topic, json.dumps(subtopics or []), datetime.now()))
        
        conn.commit()
        logger.info(f"Successfully saved topic selection: user={user_id}, topic={topic}")
        
    except sqlite3.Error as e:
        logger.error(f"Database error saving topic selection: {e}")
        conn.rollback()
        raise Exception(f"Database error: {str(e)}")
    except Exception as e:
        logger.error(f"Error saving topic selection: {e}")
        conn.rollback()
        raise
    finally:
        conn.close()

# 4. ALSO ADD this method to DatabaseManager class for retrieving topic selection:

@staticmethod
def get_topic_selection(user_id: str) -> Optional[Dict]:
    """Get user's topic selection"""
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    
    try:
        cursor.execute('''
            SELECT * FROM user_topic_selection WHERE user_id = ?
        ''', (user_id,))
        
        row = cursor.fetchone()
        if row:
            columns = [description[0] for description in cursor.description]
            selection = dict(zip(columns, row))
            
            # Parse subtopics JSON
            if selection.get('subtopics'):
                try:
                    selection['subtopics'] = json.loads(selection['subtopics'])
                except json.JSONDecodeError:
                    selection['subtopics'] = []
            else:
                selection['subtopics'] = []
            
            return selection
        return None
        
    except Exception as e:
        logger.error(f"Error getting topic selection: {e}")
        return None
    finally:
        conn.close()

# 5. ADD debug endpoint to main.py for troubleshooting:

@app.get("/admin/debug-topic-selection/{user_id}")
async def debug_topic_selection(user_id: str):
    """Debug topic selection for a user"""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        # Check if user exists
        cursor.execute("SELECT id, name, phone_number FROM users WHERE id = ?", (user_id,))
        user = cursor.fetchone()
        
        # Check if topic selection table exists
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='user_topic_selection'")
        table_exists = cursor.fetchone() is not None
        
        # Get table structure if exists
        table_info = {}
        if table_exists:
            cursor.execute("PRAGMA table_info(user_topic_selection)")
            table_info = [{"name": col[1], "type": col[2]} for col in cursor.fetchall()]
        
        # Get existing topic selections
        topic_selections = []
        if table_exists:
            cursor.execute("SELECT * FROM user_topic_selection WHERE user_id = ?", (user_id,))
            selections = cursor.fetchall()
            if selections:
                cursor.execute("PRAGMA table_info(user_topic_selection)")
                columns = [col[1] for col in cursor.fetchall()]
                topic_selections = [dict(zip(columns, row)) for row in selections]
        
        # Get available topics
        available_topics = list(TOPIC_ASSESSMENT_QUESTIONS.keys())
        
        conn.close()
        
        return {
            "user_exists": user is not None,
            "user_info": {
                "id": user[0] if user else None,
                "name": user[1] if user else None,
                "phone": user[2] if user else None
            } if user else None,
            "topic_selection_table": {
                "exists": table_exists,
                "structure": table_info
            },
            "existing_selections": topic_selections,
            "available_topics": available_topics,
            "sample_questions": {
                topic: len(TOPIC_ASSESSMENT_QUESTIONS[topic]["questions"]) 
                for topic in available_topics
            }
        }
        
    except Exception as e:
        logger.error(f"Debug error: {e}")
        return {"error": str(e)}

# 6. ADD a test endpoint to verify everything works:

@app.post("/admin/test-topic-selection")
async def test_topic_selection():
    """Test topic selection with AI-generated 5 assessment questions via Groq/Ollama, using a topic from DB."""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()

        # 1. Get or create a test user
        cursor.execute("SELECT id FROM users LIMIT 1")
        user = cursor.fetchone()

        if not user:
            test_user_id = f"test_user_{int(datetime.now().timestamp())}"
            cursor.execute('''
                INSERT INTO users (id, phone_number, name, created_at, last_active)
                VALUES (?, ?, ?, ?, ?)
            ''', (
                test_user_id,
                f"+1{int(datetime.now().timestamp())}",
                "Test User",
                datetime.now(),
                datetime.now()
            ))
            cursor.execute(
                'INSERT INTO user_profiles (user_id, updated_at) VALUES (?, ?)',
                (test_user_id, datetime.now())
            )
        else:
            test_user_id = user[0]

        # 2. Pick a topic from DB (user_topic_selection or courses)
        cursor.execute("SELECT topic FROM user_topic_selection WHERE user_id = ? LIMIT 1", (test_user_id,))
        row = cursor.fetchone()

        if row:
            topic = row[0]
        else:
            # Fallback: pick any topic from courses table if available
            cursor.execute("SELECT title FROM courses LIMIT 1")
            course_row = cursor.fetchone()
            if course_row:
                topic = course_row[0]
            else:
                # Final fallback: set a default topic
                topic = "linear_regression"

        conn.commit()
        conn.close()

        # 3. Generate 5 assessment questions for the topic
        prompt = f"""
        Create exactly 5 assessment questions to determine a user's understanding of {topic}.
        Each question should be open-ended and include:
        - id: unique short id
        - question: the text of the question
        - type: "open_ended"
        - difficulty: integer from 1 to 5
        - expected_keywords: list of keywords expected in the answer
        - category: one of ["fundamentals","concepts","interpretation","evaluation","advanced"]

        Return only valid JSON:
        {{
            "questions": [ {{ "id": "...", "question": "...", "type": "open_ended", "difficulty": 3,
                               "expected_keywords": ["..."], "category": "concepts" }} ]
        }}
        """

        ai_response = await curriculum_generator.generate_completion_with_fallback(prompt)
        try:
            questions_data = curriculum_generator.extract_json_from_response(ai_response)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to parse AI response: {e}")

        # 4. Store generated questions in DB and memory
        db_manager.save_topic_selection(test_user_id, topic, subtopics=[])
        TOPIC_ASSESSMENT_QUESTIONS[topic] = questions_data

        return {
            "test_passed": True,
            "test_user_id": test_user_id,
            "topic": topic,
            "questions_generated": len(questions_data.get("questions", [])),
            "questions": questions_data.get("questions", [])
        }

    except Exception as e:
        logger.error(f"Test failed: {e}", exc_info=True)
        return {"test_passed": False, "error": str(e)}
  
@app.post("/test-understanding/start")
async def start_understanding_test(user_id: str, topic: str):
    """
    Start a 5-question test to assess user's understanding of a topic.
    """
    try:
        # Generate 5 questions with AI
        prompt = f"""
You are a JSON API. Output ONLY valid JSON without extra text or markdown.

Create exactly 5 open-ended assessment questions for topic: '{topic}'.
Each question must have:
- "id": a unique UUID string
- "question": the open-ended question text
- "expected_keywords": list of key terms expected in the answer

Return in this exact format:
{{
  "questions": [
    {{
      "id": "uuid",
      "question": "Q text",
      "expected_keywords": ["term1", "term2"]
    }}
  ]
}}
"""


        ai_response = await curriculum_generator.generate_completion_with_fallback(prompt)
        questions_data = curriculum_generator.extract_json_from_response(ai_response)

        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()

        # Store in DB (without answers yet)
        for q in questions_data["questions"]:
            cursor.execute("""
                INSERT INTO assessment_responses
                (id, user_id, question_id, answer, confidence_level, time_taken,
                 is_correct, difficulty_level, category, level_name)
                VALUES (?, ?, ?, NULL, NULL, NULL, NULL, NULL, ?, NULL)
            """, (
                str(uuid.uuid4()), user_id, q["id"], q.get("category", "concepts")
            ))

        conn.commit()
        conn.close()

        return {
            "success": True,
            "topic": topic,
            "questions": questions_data["questions"]
        }

    except Exception as e:
        logger.error(f"Error starting understanding test: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/test-understanding/submit")
async def submit_understanding_answer(user_id: str, question_id: str, answer: str, total_questions: int = 5):
    """
    Submit answer for a test question, AI grades it (out of 100) with RL adjustment,
    and if last question -> give final suggested level.
    """
    import re, json

    def safe_extract_json(text):
        """Extract JSON object from AI text output safely."""
        try:
            clean_text = re.sub(r"```(?:json)?", "", text)
            clean_text = clean_text.replace("```", "").strip()
            match = re.search(r"\{[\s\S]*\}", clean_text)
            if match:
                return json.loads(match.group(0).strip())
            else:
                raise ValueError("No JSON object found")
        except Exception:
            # Fallback minimal grading if AI fails
            return {"score": 50, "feedback": "Could not parse AI feedback, default score applied."}

    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()

        # Fetch question category
        cursor.execute("""
            SELECT category FROM assessment_responses 
            WHERE question_id = ? AND user_id = ?
        """, (question_id, user_id))
        row = cursor.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Question not found for this user")
        category = row[0]

        # Fetch user's past learning profile for RL-based grading
        cursor.execute("""
            SELECT knowledge_level, learning_speed, confidence_pattern
            FROM user_profiles WHERE user_id = ?
        """, (user_id,))
        profile = cursor.fetchone() or (0.5, 0.5, "medium")
        knowledge_level, learning_speed, confidence_pattern = profile

        # AI-based grading
        grading_prompt = f"""
        You are an expert evaluator for adaptive learning.
        Grade the user's answer to the question (category: {category}).

        User Profile:
        - Knowledge Level: {knowledge_level}
        - Learning Speed: {learning_speed}
        - Confidence Pattern: {confidence_pattern}

        The grading should:
        - Be out of 100 points.
        - Reward partial correctness proportionally.
        - Consider user's profile (if low knowledge level, give credit for partial understanding).
        - Adjust difficulty expectation based on past learning speed and confidence.

        Return JSON ONLY: {{"score": int, "feedback": "short constructive feedback"}}

        Question ID: {question_id}
        User Answer: {answer}
        """

        ai_eval = await curriculum_generator.generate_completion_with_fallback(grading_prompt)
        eval_data = safe_extract_json(ai_eval)

        # RL adjustment
        adjusted_score = eval_data.get("score", 50)
        expected_base = knowledge_level * 100
        if adjusted_score > expected_base:
            adjusted_score += min(5, adjusted_score * 0.05)
        elif adjusted_score < expected_base:
            adjusted_score -= min(5, expected_base * 0.05)
        adjusted_score = max(0, min(100, round(adjusted_score)))

        # Store result
        cursor.execute("""
            UPDATE assessment_responses
            SET answer = ?, is_correct = ?, difficulty_level = ?, category = ?, level_name = ?
            WHERE user_id = ? AND question_id = ?
        """, (
            answer,
            1 if adjusted_score >= 60 else 0,
            None,
            category,
            None,
            user_id,
            question_id
        ))
        conn.commit()

        # Count answered so far
        cursor.execute("""
            SELECT COUNT(*) FROM assessment_responses
            WHERE user_id = ? AND answer IS NOT NULL
        """, (user_id,))
        answered_count = cursor.fetchone()[0]

        # If last question -> compute final score
        if answered_count >= total_questions:
            cursor.execute("""
                SELECT AVG(CASE WHEN is_correct = 1 THEN 100 ELSE 0 END)
                FROM assessment_responses
                WHERE user_id = ?
            """, (user_id,))
            final_score = cursor.fetchone()[0] or 0
            if final_score < 40:
                level = "Beginner"
            elif final_score < 70:
                level = "Intermediate"
            else:
                level = "Advanced"
            conn.close()
            return {
                "success": True,
                "final_score": round(final_score, 2),
                "suggested_level": level
            }

        conn.close()
        return {
            "success": True,
            "score": adjusted_score,
            "feedback": eval_data.get("feedback", "No feedback available"),
            "answered_so_far": answered_count,
            "remaining": total_questions - answered_count
        }

    except Exception as e:
        logger.error(f"Error submitting test answer: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/learning/set-preferences")
async def set_learning_preferences(preferences: LearningPreferences):
    """Set learning preferences and generate personalized course"""
    try:
        # Get user's topic and level from latest assessment
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT topic, current_level FROM user_topic_progress 
            WHERE user_id = ? ORDER BY last_assessed DESC LIMIT 1
        ''', (preferences.user_id,))
        
        result = cursor.fetchone()
        if not result:
            raise HTTPException(status_code=400, detail="No topic assessment found. Please complete assessment first.")
        
        topic, level = result
        
        # Save preferences
        cursor.execute('''
            INSERT OR REPLACE INTO user_learning_preferences 
            (user_id, duration_weeks, daily_time_minutes, learning_style, 
             difficulty_preference, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (preferences.user_id, preferences.duration_weeks, preferences.daily_time_minutes,
              preferences.learning_style, preferences.difficulty_preference, datetime.now()))
        
        conn.commit()
        conn.close()
        
        # Generate personalized course
        course = await curriculum_generator.generate_personalized_course_modules(
            preferences.user_id, topic, level, preferences
        )
        
        return {
            "success": True,
            "message": "Learning preferences set and course generated!",
            "course": course,
            "schedule_summary": {
                "total_weeks": preferences.duration_weeks,
                "daily_minutes": preferences.daily_time_minutes,
                "total_modules": len(course.modules),
                "topic": topic,
                "level": level
            },
            "next_steps": "Start with Module 1 or view full course schedule"
        }
        
    except Exception as e:
        logger.error(f"Error setting preferences: {e}")
        raise HTTPException(status_code=500, detail="Failed to set preferences and generate course")



# make sure this matches your setup

import json
import re
from fastapi import HTTPException
from typing import Optional

import uuid

async def ai_generate_course_outline(
    user_id: str,
    topic: str,
    level: str,
    pacing: Optional[str] = None,
    duration_weeks: Optional[int] = None
):
    pacing_text = pacing or "self-paced"
    duration_weeks = duration_weeks or 4
    estimated_total_hours = round(duration_weeks * 1.94, 2)

    # 1. Pull full user context from DB
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))
    user_row = cursor.fetchone()
    user_columns = [desc[0] for desc in cursor.description] if user_row else []
    user_profile = dict(zip(user_columns, user_row)) if user_row else {}

    cursor.execute("SELECT * FROM user_profiles WHERE user_id = ?", (user_id,))
    prof_row = cursor.fetchone()
    prof_cols = [desc[0] for desc in cursor.description] if prof_row else []
    profile_details = dict(zip(prof_cols, prof_row)) if prof_row else {}

    cursor.execute("SELECT * FROM user_learning_goals WHERE user_id = ?", (user_id,))
    goals = cursor.fetchall()

    cursor.execute("SELECT * FROM user_topic_selection WHERE user_id = ?", (user_id,))
    topics = cursor.fetchall()

    cursor.execute("SELECT * FROM courses WHERE user_id = ?", (user_id,))
    prev_courses = cursor.fetchall()

    conn.close()

    # 2. Create rich user context for AI
    user_context = {
        "profile": user_profile,
        "details": profile_details,
        "goals": goals,
        "topics": topics,
        "previous_courses": prev_courses
    }

    # 3. AI prompt
    prompt = f"""
    You are an expert course designer that creates *deeply personalized* learning experiences.

    USER CONTEXT:
    {json.dumps(user_context, default=str)}

    TASK:
    Create a complete professional course JSON for a {level} course on "{topic}" in the style of Udemy/Coursera.

    MANDATORY STRUCTURE:
    EXACTLY match the structure in this example (ids can differ but keep the hierarchy and field names identical):
    {json.dumps({
        "course_id": str(uuid.uuid4()),
        "title": "Example Course",
        "description": "Example description",
        "estimated_duration": 7.75,
        "difficulty_progression": ["basic"],
        "modules_count": 4,
        "modules": [
            {
                "id": str(uuid.uuid4()),
                "title": "Module Title",
                "goal": "Module goal",
                "estimated_hours": 1.5,
                "lessons": [
                    {
                        "id": str(uuid.uuid4()),
                        "title": "Lesson Title",
                        "duration_minutes": 30,
                        "content": "Lesson content"
                    }
                ],
                "quizzes": [
                    {
                        "id": str(uuid.uuid4()),
                        "type": "mcq",
                        "question": "Sample question",
                        "options": ["A", "B", "C"],
                        "answer": "A",
                        "weight": 0.5
                    }
                ],
                "puzzles": [
                    {
                        "prompt": "Puzzle prompt",
                        "solution": "Puzzle solution"
                    }
                ],
                "project": {
                    "id": str(uuid.uuid4()),
                    "description": "Project description",
                    "requirements": ["Req 1"],
                    "deliverables": ["Deliverable 1"],
                    "estimated_hours": 2
                }
            }
        ],
        "created_at": str(datetime.now())
    }, indent=2)}

    PERSONALIZATION RULES:
    1. Each "content" field must explain concepts based on the user's profile, goals, topics, and previous learning history.
    2. Use the user’s preferred learning style and pace.
    3. Provide real-life applications and examples relevant to their goals and past experiences.
    4. Keep explanations clear, adaptive, and motivating.

    Return ONLY valid JSON with the above structure.
    """

    # 4. Try Groq → Ollama → Fallback
    try:
        ai_text = await curriculum_generator.generate_completion_with_fallback(prompt, max_tokens=7000)
        course_data = curriculum_generator.extract_json_from_response(ai_text)
    except Exception as e:
        logger.error(f"AI failed, using fallback template: {e}")
        course_data = get_fixed_fallback_course(topic, level, estimated_total_hours)

    # 5. Ensure unique IDs
    def assign_uuids(obj):
        if isinstance(obj, dict):
            for key in obj:
                if key == "id":
                    obj[key] = str(uuid.uuid4())
                else:
                    assign_uuids(obj[key])
        elif isinstance(obj, list):
            for item in obj:
                assign_uuids(item)

    assign_uuids(course_data)

    return course_data


@app.post("/course/create")
async def create_course_structure(
    user_id: str = Body(...),
    topic: str = Body(...),
    level: str = Body("basic"),
    pacing: Optional[str] = Body(None),
    duration_weeks: Optional[int] = Body(None)
):
    try:
        user_profile = db_manager.get_user_profile(user_id)
        if not user_profile:
            raise HTTPException(status_code=404, detail="User not found")

        # Generate AI-personalized course
        course_data = await ai_generate_course_outline(user_id, topic, level, pacing, duration_weeks)

        if "modules" not in course_data:
            raise HTTPException(status_code=500, detail="Invalid AI course output")

        course_id = course_data.get("course_id", str(uuid.uuid4()))
        title = course_data.get("title", topic.title())
        description = course_data.get("description", f"{level.title()} level course on {topic}")
        total_hours = float(course_data.get("estimated_duration", duration_weeks * 2 if duration_weeks else 8))
        difficulty_progression = json.dumps(course_data.get("difficulty_progression", [level]))

        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO courses (id, user_id, title, description, estimated_duration, difficulty_progression, modules, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            course_id, user_id, title, description, total_hours, difficulty_progression,
            json.dumps(course_data["modules"]), datetime.now()
        ))

        conn.commit()
        conn.close()

        return {
            "success": True,
            "course_id": course_id,
            "title": title,
            "description": description,
            "pacing": course_data.get("pacing", "self-paced"),
            "total_hours": total_hours,
            "duration_weeks": course_data.get("duration_weeks"),
            "modules_count": len(course_data["modules"]),
            "modules": course_data["modules"]
        }

    except Exception as e:
        logger.error(f"Error creating course: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


def get_fixed_fallback_course(topic: str, level: str, estimated_total_hours: float):
    """Offline fallback template in case AI fails."""
    return {
        "course_id": str(uuid.uuid4()),
        "title": f"{topic.title()} - {level.title()} Level",
        "description": f"Offline generated {level} course for {topic}",
        "estimated_duration": estimated_total_hours,
        "difficulty_progression": [level],
        "modules_count": 1,
        "modules": [
            {
                "id": str(uuid.uuid4()),
                "title": "Offline Sample Module",
                "goal": "Basic understanding",
                "estimated_hours": 1.5,
                "lessons": [
                    {
                        "id": str(uuid.uuid4()),
                        "title": "Offline Lesson",
                        "duration_minutes": 30,
                        "content": "This is an offline placeholder lesson."
                    }
                ],
                "quizzes": [],
                "puzzles": [],
                "project": {
                    "id": str(uuid.uuid4()),
                    "description": "Offline placeholder project",
                    "requirements": [],
                    "deliverables": [],
                    "estimated_hours": 1
                }
            }
        ],
        "created_at": str(datetime.now())
    }


# Endpoint 2: View course + modules (for UI)
@app.get("/course/{course_id}/view")
async def view_course(course_id: str):
    """
    Return the full course JSON stored in DB (modules, lessons, quizzes, milestones).
    """
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT id, user_id, title, description, estimated_duration, modules FROM courses WHERE id = ?", (course_id,))
        row = cursor.fetchone()
        conn.close()

        if not row:
            raise HTTPException(status_code=404, detail="Course not found")

        course = {
            "id": row[0],
            "user_id": row[1],
            "title": row[2],
            "description": row[3],
            "estimated_duration": row[4],
            "modules": json.loads(row[5]) if row[5] else []
        }
        return {"success": True, "course": course}
    except Exception as e:
        logger.error(f"Error viewing course: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/update-level")
async def update_user_level(
    user_id: str = Body(...),
    lesson_id: str = Body(...),
    course_id: str = Body(...),
    score: float = Body(..., description="Score percentage or raw value"),
    xp_earned: Optional[float] = Body(None, description="Optional XP override")
):
    """
    Updates user's level and XP after completing a lesson.
    Uses RL agent to decide pass/fail and adjust learning path.
    """
    try:
        # Get user profile
        user_profile = db_manager.get_user_profile(user_id)
        if not user_profile:
            raise HTTPException(status_code=404, detail="User profile not found")

        # Get lesson details
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT modules FROM courses WHERE id = ?", (course_id,))
        course_row = cursor.fetchone()
        if not course_row:
            raise HTTPException(status_code=404, detail="Course not found")
        
        modules = json.loads(course_row[0])
        lesson_data = None
        for m in modules:
            for lesson in m.get("lessons", []):
                if str(lesson.get("id")) == str(lesson_id):
                    lesson_data = lesson
                    break
            if lesson_data:
                break

        if not lesson_data:
            raise HTTPException(status_code=404, detail="Lesson not found in course")

        # RL agent calculates outcome
        rl_agent = AdvancedCurriculumRLAgent()
        rl_result = rl_agent.evaluate_lesson_performance(
            user_profile=user_profile,
            lesson_details=lesson_data,
            score=score
        )

        # RL returns XP, pass/fail, next difficulty adjustments
        passed = rl_result.get("passed", False)
        calculated_xp = xp_earned if xp_earned is not None else rl_result.get("xp", 0)
        new_level = rl_result.get("new_level", user_profile.get("recommended_starting_level", "beginner"))

        # Update progress in DB
        cursor.execute("""
            INSERT INTO user_progress (user_id, course_id, lesson_id, score, xp, passed, completed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (user_id, course_id, lesson_id, score, calculated_xp, int(passed), datetime.now()))

        # Update profile stats
        cursor.execute("""
            UPDATE user_profiles
            SET knowledge_level = knowledge_level + ?,
                recommended_starting_level = ?,
                updated_at = ?
            WHERE user_id = ?
        """, (calculated_xp, new_level, datetime.now(), user_id))

        conn.commit()
        conn.close()

        return {
            "success": True,
            "passed": passed,
            "xp_gained": calculated_xp,
            "new_level": new_level,
            "lesson_id": lesson_id,
            "course_id": course_id
        }

    except Exception as e:
        logger.error(f"Error updating level: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))



@app.post("/course/{course_id}/submit-module-evaluation")
async def submit_module_evaluation(course_id: str, user_id: str = Body(...), module_id: str = Body(...),
                                   answers: Dict[str, Any] = Body(...), passing_threshold: float = Body(70.0)):
    """
    Submit module results with AI-based grading for open-ended answers, retry limits, and progression rules.
    """
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT modules FROM courses WHERE id = ?", (course_id,))
        row = cursor.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Course not found")

        modules = json.loads(row[0])
        module = next((m for m in modules if m.get("id") == module_id), None)
        if not module:
            raise HTTPException(status_code=400, detail="Module not found")

        # Check retries
        cursor.execute("""
            SELECT attempts, last_accessed FROM user_progress
            WHERE user_id=? AND course_id=? AND module_id=?
        """, (user_id, course_id, module_id))
        prog = cursor.fetchone()
        attempts = prog[0] if prog and prog[0] is not None else 0
        last_attempt_time = datetime.fromisoformat(prog[1]) if prog and prog[1] else None

        if attempts >= MAX_RETRIES_PER_MODULE:
            if last_attempt_time and (datetime.now() - last_attempt_time) < timedelta(hours=RETRY_COOLDOWN_HOURS):
                raise HTTPException(status_code=429, detail=f"Retry limit reached. Try again after cooldown.")
            else:
                attempts = 0  # reset after cooldown

        # AI grading for open-ended answers
        total_score = 0.0
        total_weight = 0.0
        quizzes = module.get("quizzes", [])

        for q in quizzes:
            qid = q["id"]
            weight = q.get("weight", 1)
            total_weight += weight
            user_answer = answers.get(qid, "")

            if q.get("type") == "mcq":
                if str(user_answer).strip().lower() == str(q["answer"]).strip().lower():
                    total_score += weight
            elif q.get("type") == "open_ended":
                ai_grade = await ai_grade_open_ended_answer(q["question"], q.get("expected_keywords", []), user_answer)
                total_score += weight * (ai_grade["score_percentage"] / 100.0)
                q["ai_feedback"] = ai_grade["feedback"]  # return feedback to user

        score_percentage = (total_score / total_weight) * 100 if total_weight > 0 else 0

        # Project completion check (if required)
        if module.get("project_required", False):
            cursor.execute("""
                SELECT status FROM interactive_submissions
                WHERE user_id=? AND content_id=? AND content_type='project'
            """, (user_id, module_id))
            project_status = cursor.fetchone()
            if not project_status or project_status[0] != "approved":
                raise HTTPException(status_code=403, detail="Project submission not approved yet.")

        passed = score_percentage >= passing_threshold

        # Update retries
        cursor.execute("""
            UPDATE user_progress
            SET attempts=?, last_accessed=?
            WHERE user_id=? AND course_id=? AND module_id=?
        """, (attempts + 1, datetime.now(), user_id, course_id, module_id))

        if passed:
            cursor.execute("""
                UPDATE user_progress
                SET status='completed', progress_percentage=100, completion_date=?
                WHERE user_id=? AND course_id=? AND module_id=?
            """, (datetime.now(), user_id, course_id, module_id))
            conn.commit()
            conn.close()
            return {"success": True, "passed": True, "score": score_percentage, "feedback": quizzes}
        else:
            conn.commit()
            conn.close()
            return {"success": True, "passed": False, "score": score_percentage, "feedback": quizzes}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error evaluating module: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# (Optional) Endpoint: Submit quiz answers — auto-grade MCQs and compute score
@app.post("/course/{course_id}/submit-quiz")
async def submit_quiz(course_id: str, user_id: str = Body(...), module_id: str = Body(...), answers: Dict[str, Any] = Body(...)):
    """
    answers: { "m1_q1": "A", "m1_q2": "B" }
    Returns computed percentage score that client can post to /submit-module-evaluation.
    """
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT modules FROM courses WHERE id = ?", (course_id,))
        row = cursor.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Course not found")
        modules = json.loads(row[0]) if row[0] else []
        module = next((m for m in modules if m.get("id") == module_id), None)
        if not module:
            raise HTTPException(status_code=400, detail="Module not found in course")

        quizzes = module.get("quizzes", [])
        if not quizzes:
            raise HTTPException(status_code=400, detail="No quizzes found for this module")

        total_weight = 0.0
        earned = 0.0
        for q in quizzes:
            qid = q.get("id")
            weight = float(q.get("weight", 1))
            total_weight += weight
            correct = False
            # MCQ auto-grade
            if q.get("type") == "mcq":
                submitted = answers.get(qid)
                if submitted is not None and str(submitted).strip().lower() == str(q.get("answer")).strip().lower():
                    earned += weight
            else:
                # For open-ended, simple keyword matching (basic)
                submitted = answers.get(qid, "")
                expected = q.get("answer") or q.get("expected_keywords", [])
                if isinstance(expected, list):
                    matches = sum(1 for k in expected if k.lower() in submitted.lower())
                    # each keyword contributes fraction
                    if expected:
                        earned += weight * (matches / len(expected))
                else:
                    # if expected is string, simple contains
                    if expected and expected.lower() in submitted.lower():
                        earned += weight

        score_pct = (earned / total_weight) * 100 if total_weight > 0 else 0.0

        # Save the submission in interactive_submissions maybe (record)
        cursor.execute('''
            INSERT INTO interactive_submissions (id, user_id, content_id, content_type, submission_data, result_data, score, attempts, completed, time_spent, hints_used)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (str(uuid.uuid4()), user_id, module_id, "quiz", json.dumps(answers), json.dumps({"score_pct": score_pct}), float(score_pct), 1, score_pct >= 70, 0.0, 0))
        conn.commit()
        conn.close()

        return {"success": True, "score_percentage": score_pct}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error grading quiz: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/dashboard/{user_id}")
async def get_dashboard(user_id: str):
    """
    Fetch all user-related data for dashboard display.
    """
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        # Get basic user info
        cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))
        user = cursor.fetchone()
        if not user:
            raise HTTPException(status_code=404, detail="User not found")

        # Get profile info
        cursor.execute("SELECT * FROM user_profiles WHERE user_id = ?", (user_id,))
        profile = cursor.fetchone()

        # Get learning goals
        cursor.execute("SELECT * FROM user_learning_goals WHERE user_id = ?", (user_id,))
        learning_goals = cursor.fetchall()

        # Get topic selections
        cursor.execute("SELECT * FROM user_topic_selection WHERE user_id = ?", (user_id,))
        topics = cursor.fetchall()

        # Get course enrollments
        cursor.execute("SELECT * FROM courses WHERE user_id = ?", (user_id,))
        courses = cursor.fetchall()

        # Get progress details
        cursor.execute("SELECT * FROM user_progress WHERE user_id = ?", (user_id,))
        progress = cursor.fetchall()

        # Get achievements
        cursor.execute("SELECT * FROM user_achievements WHERE user_id = ?", (user_id,))
        achievements = cursor.fetchall()

        # Get XP logs
        cursor.execute("SELECT * FROM user_xp_log WHERE user_id = ?", (user_id,))
        xp_logs = cursor.fetchall()

        conn.close()

        return {
            "user": dict(user),
            "profile": dict(profile) if profile else {},
            "learning_goals": [dict(row) for row in learning_goals],
            "topics_selected": [dict(row) for row in topics],
            "courses": [dict(row) for row in courses],
            "progress": [dict(row) for row in progress],
            "achievements": [dict(row) for row in achievements],
            "xp_log": [dict(row) for row in xp_logs]
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching dashboard: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/topics/available")
async def get_available_topics():
    prompt = """
    Provide a comprehensive list of available learning topics in JSON.
    The list should cover:
    - All major Machine Learning topics
    - All major Deep Learning topics
    - Other important AI, Data Science, and general education subjects
    - Include foundational, intermediate, and advanced subjects

    Each topic must be a JSON object with:
    - id: short unique identifier (snake_case)
    - title: full name of the topic
    - description: brief explanation of the topic
    - difficulty_levels: list of levels available (basic, intermediate, advanced)
    - estimated_duration: approximate time to learn (e.g., "3-5 weeks")
    - prerequisites: list of recommended prior knowledge topics

    Return only valid JSON with a key 'available_topics' containing a list of topics.
    """

    fallback_data = {
        "available_topics": [
            {
                "id": "linear_regression",
                "title": "Linear Regression",
                "description": "Learn to predict continuous values using linear relationships",
                "difficulty_levels": ["basic", "intermediate", "advanced"],
                "estimated_duration": "2-4 weeks",
                "prerequisites": ["basic_statistics"]
            },
            {
                "id": "classification", 
                "title": "Classification",
                "description": "Master techniques for categorizing data into discrete classes",
                "difficulty_levels": ["basic", "intermediate", "advanced"],
                "estimated_duration": "3-5 weeks", 
                "prerequisites": ["basic_probability"]
            },
            {
                "id": "neural_networks",
                "title": "Neural Networks",
                "description": "Understand deep learning and artificial neural networks",
                "difficulty_levels": ["basic", "intermediate", "advanced"],
                "estimated_duration": "4-6 weeks",
                "prerequisites": ["linear_algebra", "calculus"]
            }
        ]
    }

    return await ai_or_fallback(prompt, fallback_data)

@app.get("/user/{user_id}/progress-history")
async def get_progress_history(user_id: str):
    """Get detailed progress history for analytics"""
    try:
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
        
    except Exception as e:
        logger.error(f"Error loading progress history: {e}")
        raise HTTPException(status_code=500, detail="Failed to load progress history")

@app.post("/admin/reset-user-progress/{user_id}")
async def reset_user_progress(user_id: str, topic: Optional[str] = None):
    """Reset user progress for testing (admin function)"""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        if topic:
            # Reset specific topic
            cursor.execute('DELETE FROM user_topic_progress WHERE user_id = ? AND topic = ?', (user_id, topic))
            cursor.execute('DELETE FROM topic_assessments WHERE user_id = ? AND topic = ?', (user_id, topic))
        else:
            # Reset all progress
            tables_to_clear = [
                'user_topic_progress', 'topic_assessments', 'user_learning_goals',
                'user_topic_selection', 'user_learning_preferences', 'user_progress',
                'daily_schedule', 'course_milestones'
            ]
            
            for table in tables_to_clear:
                cursor.execute(f'DELETE FROM {table} WHERE user_id = ?', (user_id,))
        
        conn.commit()
        conn.close()
        
        return {
            "success": True,
            "message": f"User progress reset for {topic if topic else 'all topics'}"
        }
        
    except Exception as e:
        logger.error(f"Error resetting progress: {e}")
        raise HTTPException(status_code=500, detail="Failed to reset progress")
    

@app.get("/user/{user_id}/onboarding-status")
async def get_onboarding_status(user_id: str):
    """Get user's onboarding completion status"""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        # Check each step
        steps = {
            "goal_set": False,
            "topic_selected": False,
            "assessment_completed": False,
            "preferences_set": False,
            "course_generated": False
        }
        
        # Check goal
        cursor.execute('SELECT 1 FROM user_learning_goals WHERE user_id = ?', (user_id,))
        steps["goal_set"] = cursor.fetchone() is not None
        
        # Check topic
        cursor.execute('SELECT 1 FROM user_topic_selection WHERE user_id = ?', (user_id,))
        steps["topic_selected"] = cursor.fetchone() is not None
        
        # Check assessment
        cursor.execute('SELECT 1 FROM user_topic_progress WHERE user_id = ?', (user_id,))
        steps["assessment_completed"] = cursor.fetchone() is not None
        
        # Check preferences
        cursor.execute('SELECT 1 FROM user_learning_preferences WHERE user_id = ?', (user_id,))
        steps["preferences_set"] = cursor.fetchone() is not None
        
        # Check course
        cursor.execute('SELECT 1 FROM courses WHERE user_id = ?', (user_id,))
        steps["course_generated"] = cursor.fetchone() is not None
        
        conn.close()
        
        # Determine next step
        if not steps["goal_set"]:
            next_step = "set_goal"
        elif not steps["topic_selected"]:
            next_step = "select_topic"
        elif not steps["assessment_completed"]:
            next_step = "take_assessment"
        elif not steps["preferences_set"]:
            next_step = "set_preferences"
        elif not steps["course_generated"]:
            next_step = "generate_course"
        else:
            next_step = "start_learning"
        
        return {
            "user_id": user_id,
            "steps_completed": steps,
            "next_step": next_step,
            "onboarding_complete": all(steps.values())
        }
        
    except Exception as e:
        logger.error(f"Error checking onboarding status: {e}")
        raise HTTPException(status_code=500, detail="Failed to check onboarding status")
    

@app.post("/user/{user_id}/mark-daily-progress")
async def mark_daily_progress(user_id: str, week: int, day: int, course_id: str):
    """Mark daily schedule as completed"""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        # Update daily schedule status
        cursor.execute('''
            UPDATE daily_schedule 
            SET status = 'completed', completed_at = ?
            WHERE user_id = ? AND course_id = ? AND week = ? AND day = ?
        ''', (datetime.now(), user_id, course_id, week, day))
        
        # Check if week is completed
        cursor.execute('''
            SELECT COUNT(*) as total_days, 
                   COUNT(CASE WHEN status = 'completed' THEN 1 END) as completed_days
            FROM daily_schedule 
            WHERE user_id = ? AND course_id = ? AND week = ?
        ''', (user_id, course_id, week))
        
        result = cursor.fetchone()
        total_days, completed_days = result
        
        week_completed = completed_days >= total_days
        
        if week_completed:
            # Update weekly milestone
            cursor.execute('''
                UPDATE course_milestones 
                SET status = 'completed', completed_at = ?
                WHERE user_id = ? AND course_id = ? AND week = ?
            ''', (datetime.now(), user_id, course_id, week))
            
            # Award XP for weekly completion
            db_manager.update_user_xp(user_id, 200, 'weekly_milestone')
        
        # Award daily XP
        db_manager.update_user_xp(user_id, 50, 'daily_progress')
        
        conn.commit()
        conn.close()
        
        return {
            "success": True,
            "day_completed": True,
            "week_completed": week_completed,
            "xp_earned": 250 if week_completed else 50
        }
        
    except Exception as e:
        logger.error(f"Error marking daily progress: {e}")
        raise HTTPException(status_code=500, detail="Failed to mark progress")

if __name__ == "__main__":
    init_database()
    add_new_tables() 
    update_database_schema()
    
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)