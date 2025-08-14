from pydantic import BaseModel, validator
from typing import List, Dict, Optional, Any, Tuple, Union
import logging
import re
import requests
from typing import Union
DATABASE_PATH = "curriculum.db"
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3"


class CodeChallenge(BaseModel):
    id: str
    title: str
    description: str
    difficulty: str  # "easy", "medium", "hard"
    programming_language: str
    starter_code: str
    solution: str
    test_cases: List[Dict[str, Any]]
    hints: List[str]
    learning_objectives: List[str]
    estimated_time: int  # minutes

class Tutorial(BaseModel):
    id: str
    title: str
    description: str
    content_type: str  # "video_transcript", "interactive_text", "step_by_step"
    full_transcript: str
    key_concepts: List[str]
    code_examples: List[Dict[str, str]]  # {"language": "python", "code": "..."}
    interactive_elements: List[Dict[str, Any]]
    estimated_time: int  # minutes

class Puzzle(BaseModel):
    id: str
    title: str
    description: str
    puzzle_type: str  # "logic", "algorithm", "concept_matching", "drag_drop"
    question: str
    options: Optional[List[str]] = None  # for multiple choice
    correct_answer: str
    explanation: str
    hints: List[str]
    difficulty: str

class InteractiveExercise(BaseModel):
    id: str
    title: str
    description: str
    exercise_type: str  # "coding", "quiz", "puzzle", "project"
    content: Union[CodeChallenge, Tutorial, Puzzle, Dict[str, Any]]
    points: int
    estimated_time: int

class ChallengeSubmission(BaseModel):
    user_id: str
    challenge_id: str
    submitted_code: str
    programming_language: str

class ChallengeResult(BaseModel):
    success: bool
    score: float  # 0-1
    test_results: List[Dict[str, Any]]
    feedback: str
    hints_used: int
    execution_time: float

class UserResponse(BaseModel):
    question_id: str
    answer: str
    confidence_level: int  
    time_taken: float  

class SingleQuestionResponse(BaseModel):
    user_id: str
    question_id: str
    answer: str
    confidence_level: int
    time_taken: float

class AssessmentSubmission(BaseModel):
    user_id: str
    responses: List[UserResponse]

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

LEVEL_BASED_ASSESSMENT_QUESTIONS = {
    "fundamentals": {
        "passing_score": 0.6,  # 60% to pass
        "questions": [
            {
                "id": "fund_1",
                "question": "What is the primary difference between supervised and unsupervised learning? Provide examples of each.",
                "category": "basic_concepts",
                "difficulty": 2,
                "expected_keywords": ["labeled", "unlabeled", "classification", "clustering", "supervised", "unsupervised"],
                "cognitive_load": 3
            },
            {
                "id": "fund_2", 
                "question": "Explain what overfitting means in machine learning and mention one technique to prevent it.",
                "category": "model_validation",
                "difficulty": 3,
                "expected_keywords": ["training", "validation", "regularization", "cross-validation", "overfitting", "generalization"],
                "cognitive_load": 4
            },
            {
                "id": "fund_3",
                "question": "What is the purpose of a training set, validation set, and test set in machine learning?",
                "category": "data_splitting",
                "difficulty": 2,
                "expected_keywords": ["training", "validation", "test", "model", "evaluation", "performance"],
                "cognitive_load": 3
            },
            {
                "id": "fund_4",
                "question": "Name three common types of machine learning algorithms and give one example of each.",
                "category": "algorithm_types",
                "difficulty": 2,
                "expected_keywords": ["linear", "tree", "neural", "regression", "classification", "clustering", "svm"],
                "cognitive_load": 3
            }
        ]
    },
    "intermediate": {
        "passing_score": 0.65,
        "questions": [
            {
                "id": "int_1",
                "question": "Explain the bias-variance tradeoff and its implications for model selection.",
                "category": "model_theory",
                "difficulty": 5,
                "expected_keywords": ["bias", "variance", "tradeoff", "underfitting", "overfitting", "complexity"],
                "cognitive_load": 6
            },
            {
                "id": "int_2",
                "question": "What is cross-validation and why is it important? Describe k-fold cross-validation.",
                "category": "model_validation",
                "difficulty": 4,
                "expected_keywords": ["cross-validation", "k-fold", "validation", "generalization", "folds"],
                "cognitive_load": 5
            },
            {
                "id": "int_3",
                "question": "Explain feature engineering and mention three common feature engineering techniques.",
                "category": "feature_engineering",
                "difficulty": 5,
                "expected_keywords": ["feature", "engineering", "scaling", "encoding", "selection", "extraction"],
                "cognitive_load": 6
            },
            {
                "id": "int_4",
                "question": "What is ensemble learning? Explain the difference between bagging and boosting.",
                "category": "ensemble_methods",
                "difficulty": 6,
                "expected_keywords": ["ensemble", "bagging", "boosting", "random forest", "gradient boosting"],
                "cognitive_load": 7
            },
            {
                "id": "int_5",
                "question": "Describe gradient descent and explain the role of learning rate in the optimization process.",
                "category": "optimization",
                "difficulty": 5,
                "expected_keywords": ["gradient", "descent", "learning rate", "optimization", "convergence"],
                "cognitive_load": 6
            }
        ]
    },
    "advanced": {
        "passing_score": 0.7,
        "questions": [
            {
                "id": "adv_1",
                "question": "Explain the mathematical foundations of backpropagation in neural networks, including the chain rule.",
                "category": "deep_learning_theory",
                "difficulty": 8,
                "expected_keywords": ["backpropagation", "chain rule", "gradient", "derivative", "neural network"],
                "cognitive_load": 9
            },
            {
                "id": "adv_2",
                "question": "Describe attention mechanisms and their role in transformer architectures. How do they solve the vanishing gradient problem?",
                "category": "advanced_nlp",
                "difficulty": 9,
                "expected_keywords": ["attention", "transformer", "self-attention", "vanishing gradient", "sequence"],
                "cognitive_load": 10
            },
            {
                "id": "adv_3",
                "question": "Explain Q-learning in reinforcement learning and describe the Bellman equation.",
                "category": "reinforcement_learning",
                "difficulty": 9,
                "expected_keywords": ["Q-learning", "reinforcement", "Bellman", "equation", "value function"],
                "cognitive_load": 10
            },
            {
                "id": "adv_4",
                "question": "Describe the architecture of Generative Adversarial Networks (GANs) and explain the training challenges like mode collapse.",
                "category": "generative_models",
                "difficulty": 8,
                "expected_keywords": ["GAN", "generator", "discriminator", "mode collapse", "adversarial"],
                "cognitive_load": 9
            },
            {
                "id": "adv_5",
                "question": "Discuss MLOps principles and describe key components of a production ML pipeline including monitoring and versioning.",
                "category": "mlops",
                "difficulty": 7,
                "expected_keywords": ["MLOps", "production", "monitoring", "versioning", "pipeline", "deployment"],
                "cognitive_load": 8
            }
        ]
    }
}
