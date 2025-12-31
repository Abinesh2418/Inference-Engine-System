"""
Database Initialization Script for Model Registration

Creates the new_model_table if it doesn't exist.
Run this script once to set up the database schema.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from model_object_creation.database import engine, Base
from model_registration.model_schema import RegisteredModel

def init_model_registration_db():
    """Create the new_model_table in PostgreSQL."""
    print("Creating new_model_table...")
    
    try:
        # Create all tables defined in Base
        Base.metadata.create_all(bind=engine, tables=[RegisteredModel.__table__])
        print("✅ new_model_table created successfully!")
        print(f"   Table name: {RegisteredModel.__tablename__}")
        print(f"   Columns: {', '.join([col.name for col in RegisteredModel.__table__.columns])}")
    except Exception as e:
        print(f"❌ Error creating table: {str(e)}")
        raise

if __name__ == "__main__":
    init_model_registration_db()
