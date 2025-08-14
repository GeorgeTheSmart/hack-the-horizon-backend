import os
import logging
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


DATABASE_PATH = "curriculum.db"
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3"

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# API Keys
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
