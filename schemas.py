"""
Pydantic Schemas for DiaSmart Analytics API
"""
from pydantic import BaseModel, Field, EmailStr, validator
from typing import Optional, List
from datetime import datetime
from enum import Enum

# ==================== ENUMS ====================

class UserRole(str, Enum):
    PATIENT = "patient"
    ADMIN = "admin"

class RiskLevel(str, Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"

# ==================== AUTH SCHEMAS ====================

class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: UserRole
    user_id: int

class TokenData(BaseModel):
    email: Optional[str] = None
    role: Optional[UserRole] = None

class UserLogin(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=6)

class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=6)
    first_name: str = Field(..., min_length=1, max_length=100)
    last_name: str = Field(..., min_length=1, max_length=100)
    age: Optional[int] = Field(None, ge=18, le=120)
    gender: Optional[str] = Field(None, pattern="^(male|female|other)$")

class UserUpdate(BaseModel):
    first_name: Optional[str] = Field(None, min_length=1, max_length=100)
    last_name: Optional[str] = Field(None, min_length=1, max_length=100)
    age: Optional[int] = Field(None, ge=18, le=120)
    gender: Optional[str] = Field(None, pattern="^(male|female|other)$")

class UserResponse(BaseModel):
    id: int
    email: EmailStr
    first_name: str
    last_name: str
    role: UserRole
    is_active: bool
    age: Optional[int]
    gender: Optional[str]
    created_at: datetime
    
    class Config:
        from_attributes = True

# ==================== PREDICTION SCHEMAS ====================

class PredictionInput(BaseModel):
    """21-feature input for diabetes prediction - grouped logically"""
    
    # Step 1: Basic Metrics
    bmi: float = Field(..., ge=10, le=70, description="Body Mass Index")
    age: int = Field(..., ge=1, le=13, description="Age category (1-13)")
    sex: int = Field(..., ge=0, le=1, description="Sex (0=Female, 1=Male)")
    
    # Step 2: Health Habits
    smoker: int = Field(..., ge=0, le=1, description="Smoking status")
    phys_activity: int = Field(..., ge=0, le=1, description="Physical activity in past 30 days")
    fruits: int = Field(..., ge=0, le=1, description="Consume fruit daily")
    veggies: int = Field(..., ge=0, le=1, description="Consume vegetables daily")
    hvy_alcohol_consump: int = Field(..., ge=0, le=1, description="Heavy alcohol consumption")
    
    # Step 3: Medical History
    high_bp: int = Field(..., ge=0, le=1, description="High blood pressure")
    high_chol: int = Field(..., ge=0, le=1, description="High cholesterol")
    chol_check: int = Field(..., ge=0, le=1, description="Cholesterol check in 5 years")
    stroke: int = Field(..., ge=0, le=1, description="Ever had stroke")
    heart_disease: int = Field(..., ge=0, le=1, description="Heart disease or attack")
    diff_walk: int = Field(..., ge=0, le=1, description="Difficulty walking/climbing stairs")
    
    # Step 4: Healthcare Access & Socio-Economic
    any_healthcare: int = Field(..., ge=0, le=1, description="Have healthcare coverage")
    no_doc_bc_cost: int = Field(..., ge=0, le=1, description="Could not see doctor due to cost")
    gen_hlth: int = Field(..., ge=1, le=5, description="General health (1=Excellent, 5=Poor)")
    ment_hlth: int = Field(..., ge=0, le=30, description="Days of poor mental health (past 30)")
    phys_hlth: int = Field(..., ge=0, le=30, description="Days of poor physical health (past 30)")
    education: int = Field(..., ge=1, le=6, description="Education level (1-6)")
    income: int = Field(..., ge=1, le=8, description="Income level (1-8)")
    
    def to_model_array(self) -> List[float]:
        """Convert to array in exact order expected by the model"""
        return [
            self.high_bp,
            self.high_chol,
            self.chol_check,
            self.bmi,
            self.smoker,
            self.stroke,
            self.heart_disease,
            self.phys_activity,
            self.fruits,
            self.veggies,
            self.hvy_alcohol_consump,
            self.any_healthcare,
            self.no_doc_bc_cost,
            self.gen_hlth,
            self.ment_hlth,
            self.phys_hlth,
            self.diff_walk,
            self.sex,
            self.age,
            self.education,
            self.income
        ]

class PredictionResult(BaseModel):
    risk_score: float = Field(..., ge=0, le=1)
    risk_level: RiskLevel
    recommendation: str
    risk_factors: List[str]

class PredictionResponse(BaseModel):
    id: int
    user_id: int
    created_at: datetime
    risk_score: float
    risk_level: RiskLevel
    recommendation: Optional[str]
    
    # Key input features for display
    bmi: float
    age_category: int
    gen_hlth: int
    
    class Config:
        from_attributes = True

class PredictionHistory(BaseModel):
    predictions: List[PredictionResponse]
    total: int

# ==================== DASHBOARD SCHEMAS ====================

class DashboardStats(BaseModel):
    total_screenings: int
    risk_rate_percentage: float
    active_users: int
    system_uptime: str

class DailyScreening(BaseModel):
    date: str
    count: int

class DemographicData(BaseModel):
    label: str
    count: int
    percentage: float

class Demographics(BaseModel):
    age_distribution: List[DemographicData]
    gender_distribution: List[DemographicData]

class DashboardAnalytics(BaseModel):
    stats: DashboardStats
    daily_screenings: List[DailyScreening]
    demographics: Demographics

# ==================== AUDIT LOG SCHEMAS ====================

class AuditLogEntry(BaseModel):
    id: int
    user_email: Optional[str]
    action: str
    details: Optional[str]
    ip_address: Optional[str]
    timestamp: datetime
    
    class Config:
        from_attributes = True

class AuditLogResponse(BaseModel):
    logs: List[AuditLogEntry]
    total: int
    page: int
    page_size: int

# ==================== HEALTH SCHEMAS ====================

class HealthCheck(BaseModel):
    status: str
    version: str
    timestamp: datetime
