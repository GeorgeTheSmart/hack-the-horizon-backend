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
import hashlib
import re
from contextlib import asynccontextmanager
import pickle
import math
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import threading
import requests
from typing import List, Dict, Optional, Any, Tuple, Union
import json
import re
import ast
import subprocess
import tempfile
import os
from contextlib import contextmanager
import subprocess
import tempfile
from typing import Union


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

class CodeExecutor:
    """Safely execute and test user code submissions"""
    
    @staticmethod
    def execute_python_code(code: str, test_cases: List[Dict], timeout: int = 5) -> Dict:
        """Execute Python code with test cases"""
        results = {
            "success": True,
            "test_results": [],
            "total_tests": len(test_cases),
            "passed_tests": 0,
            "execution_error": None,
            "execution_time": 0
        }
        
        start_time = time.time()
        
        try:
            # Create a temporary file for the code
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
                f.write(code)
                temp_file = f.name
            
            for i, test_case in enumerate(test_cases):
                try:
                    # Prepare test code
                    test_code = f"""
import sys
import json
sys.path.insert(0, '.')

# User's code
{code}

# Test case
test_input = {json.dumps(test_case.get('input', {}))}
expected_output = {json.dumps(test_case.get('expected_output'))}

try:
    # Execute the test
    if 'function_name' in {json.dumps(test_case)}:
        func_name = {json.dumps(test_case.get('function_name'))}
        if isinstance(test_input, dict):
            result = globals()[func_name](**test_input)
        else:
            result = globals()[func_name](test_input)
    else:
        # Direct execution test
        exec(test_input) if isinstance(test_input, str) else None
        result = eval(test_case.get('test_expression', 'True'))
    
    print(json.dumps({{"result": result, "expected": expected_output}}))
except Exception as e:
    print(json.dumps({{"error": str(e)}}))
""".strip()

                    # Execute with timeout
                    process = subprocess.run(
                        ['python', '-c', test_code],
                        capture_output=True,
                        text=True,
                        timeout=timeout
                    )
                    
                    if process.returncode == 0:
                        try:
                            output = json.loads(process.stdout.strip().split('\n')[-1])
                            if 'error' in output:
                                test_result = {
                                    "test_case": i + 1,
                                    "passed": False,
                                    "error": output['error'],
                                    "input": test_case.get('input'),
                                    "expected": test_case.get('expected_output')
                                }
                            else:
                                passed = output['result'] == output['expected']
                                test_result = {
                                    "test_case": i + 1,
                                    "passed": passed,
                                    "actual_output": output['result'],
                                    "expected_output": output['expected'],
                                    "input": test_case.get('input')
                                }
                                if passed:
                                    results["passed_tests"] += 1
                        except json.JSONDecodeError:
                            test_result = {
                                "test_case": i + 1,
                                "passed": False,
                                "error": "Failed to parse execution result",
                                "output": process.stdout
                            }
                    else:
                        test_result = {
                            "test_case": i + 1,
                            "passed": False,
                            "error": process.stderr or "Execution failed",
                            "return_code": process.returncode
                        }
                    
                    results["test_results"].append(test_result)
                    
                except subprocess.TimeoutExpired:
                    results["test_results"].append({
                        "test_case": i + 1,
                        "passed": False,
                        "error": f"Timeout after {timeout} seconds"
                    })
                except Exception as e:
                    results["test_results"].append({
                        "test_case": i + 1,
                        "passed": False,
                        "error": f"Execution error: {str(e)}"
                    })
            
            # Clean up
            try:
                os.unlink(temp_file)
            except:
                pass
                
        except Exception as e:
            results["success"] = False
            results["execution_error"] = str(e)
        
        results["execution_time"] = time.time() - start_time
        results["score"] = results["passed_tests"] / max(results["total_tests"], 1)
        
        return results
    
    @staticmethod
    def generate_feedback(results: Dict, challenge: CodeChallenge) -> str:
        """Generate detailed feedback for code submission"""
        if not results["success"]:
            return f"❌ Execution failed: {results.get('execution_error', 'Unknown error')}"
        
        score = results["score"]
        passed = results["passed_tests"]
        total = results["total_tests"]
        
        if score == 1.0:
            feedback = f"🎉 Perfect! All {total} test cases passed!"
        elif score >= 0.8:
            feedback = f"🌟 Great job! {passed}/{total} test cases passed."
        elif score >= 0.6:
            feedback = f"👍 Good progress! {passed}/{total} test cases passed."
        elif score >= 0.4:
            feedback = f"📚 Keep working! {passed}/{total} test cases passed."
        else:
            feedback = f"🔄 Try again! {passed}/{total} test cases passed."
        
        # Add specific test failure details
        failed_tests = [t for t in results["test_results"] if not t["passed"]]
        if failed_tests and len(failed_tests) <= 3:  # Show details for up to 3 failures
            feedback += "\n\nFailed test details:"
            for test in failed_tests[:3]:
                if "error" in test:
                    feedback += f"\n• Test {test['test_case']}: {test['error']}"
                else:
                    feedback += f"\n• Test {test['test_case']}: Expected {test.get('expected_output')}, got {test.get('actual_output')}"
        
        # Add hints if many tests failed
        if score < 0.5 and challenge.hints:
            feedback += f"\n\n💡 Hint: {challenge.hints[0]}"
        
        return feedback
