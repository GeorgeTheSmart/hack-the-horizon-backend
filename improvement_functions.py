import numpy as np
from collections import defaultdict
from typing import List, Dict
from code_executor import CodeExecutor
from models import PersonalizedCourse, LearningObjective, CourseModule, UserResponse, LEVEL_BASED_ASSESSMENT_QUESTIONS, LearningSession, SingleQuestionResponse, CodeChallenge, ChallengeSubmission, UserCreate
import logging
import uuid

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def _calculate_improvement_trend(sessions: List[Dict]) -> str:
    """Calculate learning improvement trend"""
    if len(sessions) < 3:
        return "insufficient_data"
    
    recent_scores = [s['performance_score'] for s in sessions[:5]]
    older_scores = [s['performance_score'] for s in sessions[5:10]]
    
    if not older_scores:
        return "new_learner"
    
    recent_avg = np.mean(recent_scores)
    older_avg = np.mean(older_scores)
    improvement = recent_avg - older_avg
    
    if improvement > 0.15:
        return "rapidly_improving"
    elif improvement > 0.05:
        return "improving"
    elif improvement > -0.05:
        return "stable"
    else:
        return "declining"
    
def generate_fallback_course(self, user_profile: Dict, user_id: str) -> PersonalizedCourse:
    """Generate a basic fallback course when AI generation fails"""
    logger.info("Generating fallback course due to AI generation failure")
    
    # Create a simple, functional course
    objectives = [
        LearningObjective(
            id="fallback_obj_1",
            title="Introduction to Machine Learning",
            description="Learn the basics of ML concepts and terminology",
            difficulty_level=3,
            prerequisites=[],
            estimated_time=2,
            cognitive_load=4.0
        )
    ]
    
    modules = [
        CourseModule(
            id="fallback_module_1",
            title="Machine Learning Fundamentals",
            description="A comprehensive introduction to machine learning concepts",
            objectives=objectives,
            content="This module covers the fundamental concepts of machine learning, including supervised and unsupervised learning, basic algorithms, and practical applications.",
            exercises=[{
                "type": "reading",
                "title": "ML Concepts Review",
                "description": "Review key machine learning concepts",
                "difficulty": 3,
                "estimated_time": 30,
                "cognitive_load": 4,
                "success_criteria": ["Understanding of basic ML concepts"]
            }],
            difficulty_level=3,
            estimated_time=3,
            prerequisite_modules=[]
        )
    ]
    
    course = PersonalizedCourse(
        user_id=user_id,
        course_id=str(uuid.uuid4()),
        title="Personalized AI/ML Learning Path",
        description="A customized learning path based on your profile and assessment results",
        modules=modules,
        estimated_duration=10,
        difficulty_progression=[3],
        adaptive_parameters={
            "difficulty_adaptation_rate": 0.2,
            "content_adjustment_frequency": 2
        }
    )
    
    return course

def _find_optimal_session_length(sessions: List[Dict]) -> int:
    """Find optimal session length based on performance"""
    if not sessions:
        return 30
    
    duration_performance = defaultdict(list)
    for session in sessions:
        duration_range = int(session['duration'] / 60 / 15) * 15
        efficiency = session['performance_score'] / max(session['duration'] / 60, 0.1)
        duration_performance[duration_range].append(efficiency)
    
    best_duration = 30
    best_efficiency = 0
    
    for duration, efficiencies in duration_performance.items():
        avg_efficiency = np.mean(efficiencies)
        if avg_efficiency > best_efficiency:
            best_efficiency = avg_efficiency
            best_duration = duration
    
    return max(15, min(90, best_duration))

def _analyze_performance_patterns(sessions: List[Dict]) -> str:
    """Analyze when user performs best"""
    return "consistent_throughout_day"

def _analyze_mistake_patterns(sessions: List[Dict]) -> List[str]:
    """Analyze common mistake patterns"""
    patterns = []
    if not sessions:
        return patterns
    
    avg_mistakes = np.mean([s['mistakes_made'] for s in sessions])
    avg_hints = np.mean([s['hints_used'] for s in sessions])
    
    if avg_mistakes > 5:
        patterns.append("high_error_rate")
    if avg_hints > 3:
        patterns.append("frequent_help_needed")
    
    return patterns

def _predict_future_performance(user_profile: Dict, sessions: List[Dict]) -> Dict:
    """Predict future learning performance"""
    if len(sessions) < 3:
        return {"prediction": "insufficient_data"}
    
    recent_performance = [s['performance_score'] for s in sessions[:5]]
    trend = np.polyfit(range(len(recent_performance)), recent_performance, 1)[0]
    current_avg = np.mean(recent_performance)
    predicted_next = current_avg + trend
    confidence = max(0, 1 - np.std(recent_performance))
    
    return {
        "predicted_next_session_performance": min(1.0, max(0.0, predicted_next)),
        "confidence_level": confidence,
        "trend": "improving" if trend > 0.02 else "declining" if trend < -0.02 else "stable",
        "recommended_focus": user_profile.get('weak_areas', ['general_improvement'])[0] if user_profile.get('weak_areas') else 'maintain_progress'
    }
