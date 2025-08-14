
from typing import List, Dict, Optional, Any, Tuple
import numpy as np
from datetime import datetime, timedelta
from collections import defaultdict, deque
import logging
import sqlite3
from contextlib import asynccontextmanager
import math
from sklearn.preprocessing import StandardScaler
from typing import List, Dict, Optional, Any, Tuple, Union
import json
import re
import os

DATABASE_PATH = "curriculum.db"
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AdvancedCurriculumRLAgent:
    def __init__(self):
        self.learning_rate = 0.15
        self.discount_factor = 0.95
        self.epsilon = 0.2
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.05
        # Multi-dimensional state and action spaces
        self.q_table = defaultdict(lambda: defaultdict(float))
        self.state_visits = defaultdict(int)
        self.action_history = defaultdict(list)
        # User clustering for collaborative filtering
        self.user_clusters = {}
        self.cluster_model = None
        self.scaler = StandardScaler()
        # Experience replay buffer
        self.experience_buffer = deque(maxlen=10000)
        # Enhanced action space
        self.action_space = [
            "increase_difficulty_gradually",
            "increase_difficulty_significantly", 
            "decrease_difficulty_gradually",
            "decrease_difficulty_significantly",
            "add_more_examples",
            "add_advanced_concepts",
            "increase_practice_exercises",
            "add_conceptual_exercises",
            "add_project_based_learning",
            "focus_on_weak_areas",
            "reinforce_strong_areas",
            "adjust_cognitive_load",
            "increase_interactivity",
            "add_visual_content",
            "add_theoretical_depth",
            "simplify_explanations",
            "add_real_world_applications",
            "increase_assessment_frequency",
            "provide_additional_resources",
            "adjust_pacing"
        ]
        self.feature_weights = {
            'knowledge_level': 0.25,
            'learning_speed': 0.20,
            'performance_trend': 0.20,
            'engagement_level': 0.15,
            'cognitive_load': 0.10,
            'time_since_last_session': 0.10
        }
        self.load_from_database()
    def load_from_database(self):
        """Load RL agent data from database"""
        try:
            conn = sqlite3.connect(DATABASE_PATH)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT state_representation, action, q_value, user_id
                FROM rl_agent_data
                WHERE timestamp > datetime('now', '-30 days')
            ''')
            for row in cursor.fetchall():
                state, action, q_value, user_id = row
                self.q_table[state][action] = q_value
                self.state_visits[state] += 1
            conn.close()
            logger.info("RL agent data loaded from database")
        except Exception as e:
            logger.error(f"Error loading RL data: {e}")
    
    def save_to_database(self, user_id: str, state: str, action: str, reward: float, next_state: str, q_value: float):
        """Save RL agent experience to database"""
        try:
            conn = sqlite3.connect(DATABASE_PATH)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO rl_agent_data 
                (user_id, state_representation, action, reward, next_state, q_value, exploration_factor)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (user_id, state, action, reward, next_state, q_value, self.epsilon))
            
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Error saving RL data: {e}")
    
    def get_enhanced_user_state(self, user_profile: Dict, recent_sessions: List[Dict]) -> str:
        """Create comprehensive state representation"""
        # Basic profile features
        knowledge_level = user_profile.get('knowledge_level', 0)
        learning_speed = user_profile.get('learning_speed', 0)
        
        # Calculate performance trend
        if recent_sessions:
            recent_scores = [s.get('performance_score', 0) for s in recent_sessions[-5:]]
            performance_trend = np.mean(np.diff(recent_scores)) if len(recent_scores) > 1 else 0
            avg_engagement = np.mean([s.get('engagement_score', 0) for s in recent_sessions])
            avg_cognitive_load = np.mean([s.get('cognitive_load', 5) for s in recent_sessions])
            
            # Time since last session
            if recent_sessions:
                last_session_time = datetime.fromisoformat(recent_sessions[-1].get('timestamp', datetime.now().isoformat()))
                time_since_last = (datetime.now() - last_session_time).total_seconds() / 3600  # hours
            else:
                time_since_last = 48  # default to 2 days
        else:
            performance_trend = 0
            avg_engagement = 0.5
            avg_cognitive_load = 5
            time_since_last = 48
        
        # Discretize continuous values for state representation
        knowledge_bin = min(int(knowledge_level / 2), 4)  # 0-4
        speed_bin = min(int(learning_speed / 2), 4)        # 0-4
        trend_bin = max(0, min(int((performance_trend + 1) * 2), 4))  # 0-4
        engagement_bin = min(int(avg_engagement * 4), 3)   # 0-3
        load_bin = min(int(avg_cognitive_load / 2), 4)     # 0-4
        time_bin = min(int(time_since_last / 12), 3)       # 0-3 (0-12h, 12-24h, 24-36h, 36h+)
        
        state = f"{knowledge_bin}_{speed_bin}_{trend_bin}_{engagement_bin}_{load_bin}_{time_bin}"
        return state
    
    def select_action_with_exploration_strategies(self, state: str, user_profile: Dict) -> str:
        """Advanced action selection with multiple exploration strategies"""
        # Update epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        # UCB (Upper Confidence Bound) exploration
        if state not in self.q_table or not self.q_table[state]:
            return np.random.choice(self.action_space)
        
        total_visits = self.state_visits[state]
        
        if total_visits < len(self.action_space):
            # Ensure all actions are tried at least once
            untried_actions = [a for a in self.action_space if a not in self.q_table[state]]
            if untried_actions:
                return np.random.choice(untried_actions)
        
        # UCB action selection
        ucb_values = {}
        for action in self.action_space:
            q_value = self.q_table[state].get(action, 0)
            action_visits = len([h for h in self.action_history[state] if h == action])
            
            if action_visits == 0:
                ucb_values[action] = float('inf')
            else:
                exploration_bonus = math.sqrt(2 * math.log(total_visits) / action_visits)
                ucb_values[action] = q_value + exploration_bonus
        
        # Choose action with highest UCB value
        best_action = max(ucb_values.items(), key=lambda x: x[1])[0]
        
        # Add some randomness based on user's learning style
        learning_style = user_profile.get('learning_style', 'textual')
        if learning_style == 'visual' and np.random.random() < 0.1:
            visual_actions = ["add_visual_content", "increase_interactivity", "add_real_world_applications"]
            visual_actions = [a for a in visual_actions if a in self.action_space]
            if visual_actions:
                best_action = np.random.choice(visual_actions)
        
        return best_action
    
    def calculate_comprehensive_reward(self, user_feedback: Dict, user_profile: Dict, previous_sessions: List[Dict]) -> float:
        """Calculate sophisticated reward based on multiple factors"""
        base_performance = user_feedback.get('performance_score', 0)
        engagement = user_feedback.get('engagement_score', 0)
        completion_rate = user_feedback.get('completion_rate', 0)
        
        # Learning efficiency (performance / time)
        time_taken = user_feedback.get('session_duration', 1)
        efficiency = base_performance / max(time_taken / 60, 0.1)  # per minute
        
        # Progress consistency
        if previous_sessions:
            recent_performances = [s.get('performance_score', 0) for s in previous_sessions[-3:]]
            consistency = 1.0 - np.std(recent_performances) if len(recent_performances) > 1 else 1.0
        else:
            consistency = 1.0
        
        # Cognitive load appropriateness (penalize if too high or too low)
        cognitive_load = user_feedback.get('cognitive_load', 5)
        optimal_load = user_profile.get('cognitive_load_capacity', 5)
        load_penalty = abs(cognitive_load - optimal_load) / 10
        
        # Retention (based on performance after time gaps)
        retention_bonus = 0
        if user_feedback.get('retention_test_score'):
            retention_bonus = user_feedback['retention_test_score'] * 0.3
        
        # Motivation and engagement trends
        motivation_trend = user_feedback.get('motivation_change', 0)  # -1 to 1
        
        # Calculate weighted reward
        reward = (
            base_performance * 0.25 +
            engagement * 0.20 +
            completion_rate * 0.15 +
            min(efficiency * 0.1, 0.2) +
            consistency * 0.10 +
            (1 - load_penalty) * 0.10 +
            retention_bonus +
            motivation_trend * 0.05
        )
        
        # Bonus for achieving learning milestones
        if user_feedback.get('milestone_achieved'):
            reward += 0.2
        
        # Penalty for high mistake rate
        mistake_rate = user_feedback.get('mistake_rate', 0)
        if mistake_rate > 0.3:
            reward -= mistake_rate * 0.1
        
        return max(0, min(reward, 1.5))  # Clamp between 0 and 1.5
    
    def update_q_value_with_experience_replay(self, user_id: str, state: str, action: str, reward: float, next_state: str):
        """Enhanced Q-learning with experience replay"""
        # Store experience
        experience = (state, action, reward, next_state)
        self.experience_buffer.append(experience)
        
        # Standard Q-update
        current_q = self.q_table[state][action]
        next_max_q = max(self.q_table[next_state].values()) if self.q_table[next_state] else 0
        
        new_q = current_q + self.learning_rate * (
            reward + self.discount_factor * next_max_q - current_q
        )
        self.q_table[state][action] = new_q
        
        # Update visit counts
        self.state_visits[state] += 1
        self.action_history[state].append(action)
        
        # Experience replay (sample and update from buffer)
        if len(self.experience_buffer) > 100:
            batch_size = min(32, len(self.experience_buffer))
            batch = np.random.choice(len(self.experience_buffer), batch_size, replace=False)
            
            for idx in batch:
                exp_state, exp_action, exp_reward, exp_next_state = self.experience_buffer[idx]
                exp_current_q = self.q_table[exp_state][exp_action]
                exp_next_max_q = max(self.q_table[exp_next_state].values()) if self.q_table[exp_next_state] else 0
                
                exp_new_q = exp_current_q + 0.05 * (  # Lower learning rate for replayed experiences
                    exp_reward + self.discount_factor * exp_next_max_q - exp_current_q
                )
                self.q_table[exp_state][exp_action] = exp_new_q
        
        # Save to database
        self.save_to_database(user_id, state, action, reward, next_state, new_q)
    
    def get_personalized_recommendations(self, user_id: str, user_profile: Dict, recent_sessions: List[Dict]) -> Dict[str, Any]:
        """Get comprehensive personalized recommendations"""
        state = self.get_enhanced_user_state(user_profile, recent_sessions)
        recommended_action = self.select_action_with_exploration_strategies(state, user_profile)
        
        # Generate specific recommendations based on action
        recommendations = {
            "primary_action": recommended_action,
            "confidence": self.q_table[state].get(recommended_action, 0),
            "state_representation": state,
            "specific_adjustments": self._generate_specific_adjustments(recommended_action, user_profile),
            "learning_path_modifications": self._suggest_path_modifications(user_profile, recent_sessions),
            "next_optimal_topics": self._predict_optimal_topics(user_profile),
            "estimated_performance_improvement": self._estimate_performance_gain(state, recommended_action)
        }
        
        return recommendations

    def _generate_specific_adjustments(self, action: str, user_profile: Dict) -> Dict[str, Any]:
        """Generate specific adjustments based on recommended action"""
        adjustments = {
            "content_modifications": [],
            "pacing_changes": {},
            "exercise_adjustments": [],
            "assessment_modifications": []
        }
        
        if "difficulty" in action:
            if "increase" in action:
                adjustments["content_modifications"].append("Add advanced examples")
                adjustments["exercise_adjustments"].append("Include challenging problems")
            else:
                adjustments["content_modifications"].append("Simplify explanations")
                adjustments["exercise_adjustments"].append("Add guided practice")
        
        if "examples" in action:
            adjustments["content_modifications"].append("Include more practical examples")
            adjustments["content_modifications"].append("Add step-by-step walkthroughs")
        
        if "cognitive_load" in action:
            current_load = user_profile.get('cognitive_load_capacity', 5)
            adjustments["pacing_changes"]["session_duration"] = max(15, min(60, current_load * 8))
            adjustments["content_modifications"].append("Break complex topics into smaller chunks")
        
        return adjustments
    
    def _suggest_path_modifications(self, user_profile: Dict, recent_sessions: List[Dict]) -> List[str]:
        """Suggest learning path modifications"""
        modifications = []
        
        weak_areas = user_profile.get('weak_areas', [])
        strong_areas = user_profile.get('strong_areas', [])
        
        if weak_areas:
            modifications.append(f"Spend extra time on {', '.join(weak_areas)}")
            modifications.append("Add remedial exercises for weak areas")
        
        if strong_areas:
            modifications.append(f"Accelerate through {', '.join(strong_areas)}")
            modifications.append("Add advanced applications for strong areas")
        
        # Analyze recent performance patterns
        if recent_sessions:
            avg_performance = np.mean([s.get('performance_score', 0) for s in recent_sessions])
            if avg_performance > 0.8:
                modifications.append("Consider skipping some introductory material")
            elif avg_performance < 0.6:
                modifications.append("Add more foundational review")
        
        return modifications
    
    def _predict_optimal_topics(self, user_profile: Dict) -> List[str]:
        """Predict optimal next topics based on user profile"""
        knowledge_level = user_profile.get('knowledge_level', 0)
        strong_areas = set(user_profile.get('strong_areas', []))
        weak_areas = set(user_profile.get('weak_areas', []))
        
        # Define topic progressions
        topic_progressions = {
            0: ["Python Basics", "Statistics Fundamentals", "Data Types"],
            2: ["NumPy", "Pandas", "Data Visualization"],
            4: ["Machine Learning Basics", "Supervised Learning", "Linear Regression"],
            6: ["Classification", "Unsupervised Learning", "Feature Engineering"],
            8: ["Neural Networks", "Deep Learning", "Advanced ML Techniques"],
            10: ["Transformers", "Reinforcement Learning", "MLOps"]
        }
        
        # Find appropriate level
        appropriate_level = max([level for level in topic_progressions.keys() if level <= knowledge_level])
        optimal_topics = topic_progressions.get(appropriate_level, topic_progressions[0])
        
        # Filter based on strong/weak areas
        if strong_areas:
            optimal_topics = [topic for topic in optimal_topics if not any(area.lower() in topic.lower() for area in strong_areas)]
        
        return optimal_topics[:3]  # Return top 3 recommendations
    
    def _estimate_performance_gain(self, state: str, action: str) -> float:
        """Estimate expected performance improvement"""
        q_value = self.q_table[state].get(action, 0)
        
        # Convert Q-value to expected performance gain (0-20%)
        expected_gain = min(q_value * 0.2, 0.2)
        return expected_gain
