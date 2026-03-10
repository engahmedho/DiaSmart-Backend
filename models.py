"""
SQLAlchemy Database Models for DiaSmart Analytics
"""
from sqlalchemy import create_engine, Column, Integer, String, Float, Boolean, DateTime, ForeignKey, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from datetime import datetime
import os

# Database configuration
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./diasmart.db")

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

class User(Base):
    """User model for authentication and profile management"""
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    first_name = Column(String(100), nullable=False)
    last_name = Column(String(100), nullable=False)
    role = Column(String(20), default="patient")  # "patient" or "admin"
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Profile fields
    age = Column(Integer, nullable=True)
    gender = Column(String(10), nullable=True)  # "male", "female", "other"
    
    # Relationships
    predictions = relationship("Prediction", back_populates="user", cascade="all, delete-orphan")
    audit_logs = relationship("AuditLog", back_populates="user", cascade="all, delete-orphan")

class Prediction(Base):
    """Prediction model for storing ML prediction results"""
    __tablename__ = "predictions"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Input features (21 features for diabetes prediction)
    high_bp = Column(Integer, nullable=False)
    high_chol = Column(Integer, nullable=False)
    chol_check = Column(Integer, nullable=False)
    bmi = Column(Float, nullable=False)
    smoker = Column(Integer, nullable=False)
    stroke = Column(Integer, nullable=False)
    heart_disease = Column(Integer, nullable=False)
    phys_activity = Column(Integer, nullable=False)
    fruits = Column(Integer, nullable=False)
    veggies = Column(Integer, nullable=False)
    hvy_alcohol_consump = Column(Integer, nullable=False)
    any_healthcare = Column(Integer, nullable=False)
    no_doc_bc_cost = Column(Integer, nullable=False)
    gen_hlth = Column(Integer, nullable=False)
    ment_hlth = Column(Integer, nullable=False)
    phys_hlth = Column(Integer, nullable=False)
    diff_walk = Column(Integer, nullable=False)
    sex = Column(Integer, nullable=False)
    age = Column(Integer, nullable=False)
    education = Column(Integer, nullable=False)
    income = Column(Integer, nullable=False)
    
    # Prediction results
    risk_score = Column(Float, nullable=False)  # 0.0 to 1.0
    risk_level = Column(String(20), nullable=False)  # "low", "moderate", "high"
    recommendation = Column(Text, nullable=True)
    
    # Relationships
    user = relationship("User", back_populates="predictions")

class AuditLog(Base):
    """Audit log for tracking system activities"""
    __tablename__ = "audit_logs"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    action = Column(String(50), nullable=False)  # "login", "prediction", "logout", etc.
    details = Column(Text, nullable=True)
    ip_address = Column(String(45), nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    user = relationship("User", back_populates="audit_logs")

# Create all tables
def init_db():
    Base.metadata.create_all(bind=engine)

# Database dependency
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
