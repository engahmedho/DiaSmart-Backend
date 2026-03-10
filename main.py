"""
DiaSmart Analytics - Main FastAPI Application
Enterprise Predictive Analytics Platform for Healthcare
"""
from fastapi import FastAPI, Depends, HTTPException, status, Request, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer
from sqlalchemy.orm import Session
from datetime import datetime, timedelta
from typing import List, Optional
import os

# Import local modules
from models import init_db, get_db, User, Prediction, AuditLog
from schemas import (
    Token, UserLogin, UserCreate, UserResponse, UserUpdate,
    PredictionInput, PredictionResult, PredictionResponse, PredictionHistory,
    DashboardStats, DashboardAnalytics, DailyScreening, Demographics, DemographicData,
    AuditLogResponse, AuditLogEntry, HealthCheck, UserRole
)
from auth_utils import (
    authenticate_user, create_user, create_access_token, get_current_user,
    require_admin, log_action, get_client_ip, get_password_hash
)
from ml_model import get_predictor

# ==================== APP CONFIGURATION ====================

app = FastAPI(
    title="DiaSmart Analytics API",
    description="Enterprise Predictive Analytics Platform for Diabetes Risk Assessment",
    version="1.0.0",
    docs_url="/docs" if os.getenv("ENV") != "production" else None,
    redoc_url="/redoc" if os.getenv("ENV") != "production" else None
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer(auto_error=False)

# Initialize on startup
@app.on_event("startup")
async def startup_event():
    init_db()
    get_predictor().load_model()
    print("DiaSmart Analytics API started successfully")

# ==================== HEALTH CHECK ====================

@app.get("/health", response_model=HealthCheck, tags=["Health"])
async def health_check():
    """Health check endpoint"""
    return HealthCheck(
        status="healthy",
        version="1.0.0",
        timestamp=datetime.utcnow()
    )

# ==================== AUTHENTICATION ROUTES ====================

@app.post("/auth/login", response_model=Token, tags=["Authentication"])
async def login(
    request: Request,
    login_data: UserLogin,
    db: Session = Depends(get_db)
):
    """Authenticate user and return JWT token"""
    user = authenticate_user(db, login_data.email, login_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    access_token = create_access_token(
        data={"sub": user.email, "role": user.role, "user_id": user.id}
    )
    
    # Log the login action
    log_action(db, "login", user.id, "User logged in", get_client_ip(request))
    
    return Token(
        access_token=access_token,
        token_type="bearer",
        role=UserRole(user.role),
        user_id=user.id
    )

@app.post("/auth/signup", response_model=UserResponse, tags=["Authentication"])
async def signup(
    request: Request,
    user_data: UserCreate,
    db: Session = Depends(get_db)
):
    """Register a new user"""
    # Check if user already exists
    existing_user = db.query(User).filter(User.email == user_data.email).first()
    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered"
        )
    
    # Create new user
    user = create_user(
        db=db,
        email=user_data.email,
        password=user_data.password,
        first_name=user_data.first_name,
        last_name=user_data.last_name,
        age=user_data.age,
        gender=user_data.gender,
        role="patient"
    )
    
    # Log the signup action
    log_action(db, "signup", user.id, "New user registered", get_client_ip(request))
    
    return user

@app.get("/auth/me", response_model=UserResponse, tags=["Authentication"])
async def get_current_user_info(current_user: User = Depends(get_current_user)):
    """Get current user profile"""
    return current_user

@app.put("/auth/me", response_model=UserResponse, tags=["Authentication"])
async def update_user_profile(
    user_update: UserUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Update current user profile"""
    if user_update.first_name:
        current_user.first_name = user_update.first_name
    if user_update.last_name:
        current_user.last_name = user_update.last_name
    if user_update.age is not None:
        current_user.age = user_update.age
    if user_update.gender:
        current_user.gender = user_update.gender
    
    current_user.updated_at = datetime.utcnow()
    db.commit()
    db.refresh(current_user)
    
    return current_user

# ==================== PREDICTION ROUTES ====================

@app.post("/predict", response_model=PredictionResult, tags=["Predictions"])
async def create_prediction(
    request: Request,
    prediction_input: PredictionInput,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Create a new diabetes risk prediction"""
    # Get predictor and make prediction
    predictor = get_predictor()
    result = predictor.predict(prediction_input)
    
    # Save prediction to database
    db_prediction = Prediction(
        user_id=current_user.id,
        high_bp=prediction_input.high_bp,
        high_chol=prediction_input.high_chol,
        chol_check=prediction_input.chol_check,
        bmi=prediction_input.bmi,
        smoker=prediction_input.smoker,
        stroke=prediction_input.stroke,
        heart_disease=prediction_input.heart_disease,
        phys_activity=prediction_input.phys_activity,
        fruits=prediction_input.fruits,
        veggies=prediction_input.veggies,
        hvy_alcohol_consump=prediction_input.hvy_alcohol_consump,
        any_healthcare=prediction_input.any_healthcare,
        no_doc_bc_cost=prediction_input.no_doc_bc_cost,
        gen_hlth=prediction_input.gen_hlth,
        ment_hlth=prediction_input.ment_hlth,
        phys_hlth=prediction_input.phys_hlth,
        diff_walk=prediction_input.diff_walk,
        sex=prediction_input.sex,
        age=prediction_input.age,
        education=prediction_input.education,
        income=prediction_input.income,
        risk_score=result.risk_score,
        risk_level=result.risk_level.value,
        recommendation=result.recommendation
    )
    
    db.add(db_prediction)
    db.commit()
    db.refresh(db_prediction)
    
    # Log the prediction
    log_action(
        db, 
        "prediction", 
        current_user.id, 
        f"Risk score: {result.risk_score:.2%}, Level: {result.risk_level.value}",
        get_client_ip(request)
    )
    
    return result

@app.get("/predict/history", response_model=PredictionHistory, tags=["Predictions"])
async def get_prediction_history(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    limit: int = Query(10, ge=1, le=100),
    offset: int = Query(0, ge=0)
):
    """Get prediction history for current user"""
    predictions = db.query(Prediction).filter(
        Prediction.user_id == current_user.id
    ).order_by(Prediction.created_at.desc()).offset(offset).limit(limit).all()
    
    total = db.query(Prediction).filter(Prediction.user_id == current_user.id).count()
    
    # Convert to response format
    prediction_responses = []
    for p in predictions:
        prediction_responses.append(PredictionResponse(
            id=p.id,
            user_id=p.user_id,
            created_at=p.created_at,
            risk_score=p.risk_score,
            risk_level=p.risk_level,
            recommendation=p.recommendation,
            bmi=p.bmi,
            age_category=p.age,
            gen_hlth=p.gen_hlth
        ))
    
    return PredictionHistory(predictions=prediction_responses, total=total)

# ==================== ADMIN DASHBOARD ROUTES ====================

@app.get("/admin/dashboard/stats", response_model=DashboardStats, tags=["Admin Dashboard"])
async def get_dashboard_stats(
    current_user: User = Depends(require_admin),
    db: Session = Depends(get_db)
):
    """Get dashboard statistics (Admin only)"""
    total_screenings = db.query(Prediction).count()
    
    # Calculate risk rate (predictions with moderate or high risk)
    high_risk_count = db.query(Prediction).filter(
        Prediction.risk_level.in_(["moderate", "high"])
    ).count()
    risk_rate = (high_risk_count / total_screenings * 100) if total_screenings > 0 else 0
    
    active_users = db.query(User).filter(User.is_active == True).count()
    
    # Mock system uptime - in production, this would come from monitoring
    system_uptime = "99.9%"
    
    return DashboardStats(
        total_screenings=total_screenings,
        risk_rate_percentage=round(risk_rate, 2),
        active_users=active_users,
        system_uptime=system_uptime
    )

@app.get("/admin/dashboard/analytics", response_model=DashboardAnalytics, tags=["Admin Dashboard"])
async def get_dashboard_analytics(
    current_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
    days: int = Query(30, ge=7, le=365)
):
    """Get dashboard analytics data (Admin only)"""
    # Get stats
    stats = await get_dashboard_stats(current_user, db)
    
    # Daily screenings (last N days)
    daily_screenings = []
    for i in range(days - 1, -1, -1):
        date = datetime.utcnow() - timedelta(days=i)
        date_str = date.strftime("%Y-%m-%d")
        
        # Count predictions for this date
        count = db.query(Prediction).filter(
            Prediction.created_at >= datetime.combine(date.date(), datetime.min.time()),
            Prediction.created_at < datetime.combine(date.date(), datetime.max.time())
        ).count()
        
        daily_screenings.append(DailyScreening(date=date_str, count=count))
    
    # Demographics - Age distribution for high-risk users
    age_distribution = []
    age_ranges = [
        (1, 3, "18-34"),
        (4, 6, "35-54"),
        (7, 9, "55-69"),
        (10, 13, "70+")
    ]
    
    high_risk_predictions = db.query(Prediction).filter(
        Prediction.risk_level.in_(["moderate", "high"])
    ).all()
    
    total_high_risk = len(high_risk_predictions)
    
    for min_age, max_age, label in age_ranges:
        count = sum(1 for p in high_risk_predictions if min_age <= p.age <= max_age)
        percentage = (count / total_high_risk * 100) if total_high_risk > 0 else 0
        age_distribution.append(DemographicData(
            label=label, count=count, percentage=round(percentage, 1)
        ))
    
    # Gender distribution
    male_count = sum(1 for p in high_risk_predictions if p.sex == 1)
    female_count = sum(1 for p in high_risk_predictions if p.sex == 0)
    
    gender_distribution = [
        DemographicData(
            label="Male",
            count=male_count,
            percentage=(male_count / total_high_risk * 100) if total_high_risk > 0 else 0
        ),
        DemographicData(
            label="Female",
            count=female_count,
            percentage=(female_count / total_high_risk * 100) if total_high_risk > 0 else 0
        )
    ]
    
    demographics = Demographics(
        age_distribution=age_distribution,
        gender_distribution=gender_distribution
    )
    
    return DashboardAnalytics(
        stats=stats,
        daily_screenings=daily_screenings,
        demographics=demographics
    )

@app.get("/admin/audit-logs", response_model=AuditLogResponse, tags=["Admin Dashboard"])
async def get_audit_logs(
    current_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    action: Optional[str] = Query(None),
    search: Optional[str] = Query(None)
):
    """Get audit logs with filtering (Admin only)"""
    query = db.query(AuditLog)
    
    # Apply filters
    if action:
        query = query.filter(AuditLog.action == action)
    
    if search:
        query = query.join(User).filter(
            (User.email.ilike(f"%{search}%")) |
            (AuditLog.details.ilike(f"%{search}%"))
        )
    
    total = query.count()
    
    logs = query.order_by(AuditLog.timestamp.desc()).offset(
        (page - 1) * page_size
    ).limit(page_size).all()
    
    # Convert to response format
    log_entries = []
    for log in logs:
        user_email = None
        if log.user_id:
            user = db.query(User).filter(User.id == log.user_id).first()
            if user:
                user_email = user.email
        
        log_entries.append(AuditLogEntry(
            id=log.id,
            user_email=user_email,
            action=log.action,
            details=log.details,
            ip_address=log.ip_address,
            timestamp=log.timestamp
        ))
    
    return AuditLogResponse(
        logs=log_entries,
        total=total,
        page=page,
        page_size=page_size
    )

@app.get("/admin/users", response_model=List[UserResponse], tags=["Admin Dashboard"])
async def get_all_users(
    current_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500)
):
    """Get all users (Admin only)"""
    users = db.query(User).offset(skip).limit(limit).all()
    return users

# ==================== MAIN ====================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
