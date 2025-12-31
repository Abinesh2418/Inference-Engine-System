"""
Database Schema for Dynamic Model Registration

Defines the new_model_table schema using SQLAlchemy.
"""

from sqlalchemy import Column, Integer, String, Boolean, DateTime, JSON, Text
from sqlalchemy.sql import func
from model_object_creation.database import Base


class RegisteredModel(Base):
    """
    Table for storing dynamically registered models.
    
    This table persists all models registered via the API endpoint,
    ensuring they remain available across application restarts.
    """
    __tablename__ = "new_model_table"
    
    # Primary key
    model_id = Column(String(255), primary_key=True, index=True)
    
    # Basic model information
    model_name = Column(String(255), nullable=False)
    model_endpoint = Column(Text, nullable=False)
    
    # Rate limiting
    rate_limit_info = Column(JSON, nullable=True)  # {"daily": 100, "per_minute": 10}
    
    # Status
    is_active = Column(Boolean, default=True, nullable=False)
    
    # Timestamps - stored in UTC (best practice), converted to IST in to_dict()
    created_at = Column(
        DateTime(timezone=True), 
        server_default=func.now(), 
        nullable=False
    )
    updated_at = Column(
        DateTime(timezone=True), 
        onupdate=func.now(), 
        nullable=True
    )
    
    def to_dict(self):
        """Convert model to dictionary with IST timezone."""
        from datetime import datetime
        from zoneinfo import ZoneInfo
        
        # Convert to IST using zoneinfo
        created_at_ist = None
        if self.created_at:
            # If timezone-aware, convert to IST, otherwise treat as UTC
            if self.created_at.tzinfo is not None:
                created_at_ist = self.created_at.astimezone(ZoneInfo("Asia/Kolkata"))
            else:
                # Assume UTC and convert to IST
                created_at_utc = self.created_at.replace(tzinfo=ZoneInfo("UTC"))
                created_at_ist = created_at_utc.astimezone(ZoneInfo("Asia/Kolkata"))
            created_at_ist = created_at_ist.strftime("%Y-%m-%d %H:%M:%S IST")
        
        updated_at_ist = None
        if self.updated_at:
            if self.updated_at.tzinfo is not None:
                updated_at_ist = self.updated_at.astimezone(ZoneInfo("Asia/Kolkata"))
            else:
                updated_at_utc = self.updated_at.replace(tzinfo=ZoneInfo("UTC"))
                updated_at_ist = updated_at_utc.astimezone(ZoneInfo("Asia/Kolkata"))
            updated_at_ist = updated_at_ist.strftime("%Y-%m-%d %H:%M:%S IST")
        
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "model_endpoint": self.model_endpoint,
            "rate_limit_info": self.rate_limit_info,
            "is_active": self.is_active,
            "created_at": created_at_ist,
            "updated_at": updated_at_ist
        }
