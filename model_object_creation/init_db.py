import sys
from dotenv import load_dotenv

# Load environment variables first
load_dotenv()

import psycopg2
from model_object_creation.database import (
    engine, 
    DATABASE_URL, 
    POSTGRES_HOST, 
    POSTGRES_USER, 
    POSTGRES_PASSWORD, 
    POSTGRES_DB, 
    POSTGRES_PORT, 
    Base
)
from model_object_creation.models import ModelObject, ModelStatus


def mask_db_url(url: str) -> str:
    try:
        return url.replace(url.split(":")[2].split("@")[0], "***")
    except:
        return "***"


def test_direct_connection():
    print("\n🔍 Testing direct PostgreSQL connection...")
    try:
        conn = psycopg2.connect(
            host=POSTGRES_HOST,
            user=POSTGRES_USER,
            password=POSTGRES_PASSWORD,
            dbname=POSTGRES_DB,
            port=int(POSTGRES_PORT)
        )
        cursor = conn.cursor()
        cursor.execute("SELECT version();")
        version = cursor.fetchone()
        print(f"✅ Direct PostgreSQL connection successful")
        print(f"   PostgreSQL version: {version[0].split(',')[0]}")
        cursor.close()
        conn.close()
        return True
    except Exception as e:
        print(f"❌ PostgreSQL connection failed: {e}")
        print(f"   Host: {POSTGRES_HOST}")
        print(f"   Port: {POSTGRES_PORT}")
        print(f"   Database: {POSTGRES_DB}")
        print(f"   User: {POSTGRES_USER}")
        return False


def create_tables():
    print("\n📋 Creating database tables...")
    try:
        Base.metadata.create_all(bind=engine)
        print("✅ Database tables created successfully!")
        print("   - model_objects (LLM inference tracking)")
        return True
    except Exception as e:
        print(f"❌ Error creating tables: {e}")
        return False


def verify_tables():
    print("\n🔎 Verifying tables...")
    try:
        conn = psycopg2.connect(
            host=POSTGRES_HOST,
            user=POSTGRES_USER,
            password=POSTGRES_PASSWORD,
            dbname=POSTGRES_DB,
            port=int(POSTGRES_PORT)
        )
        cursor = conn.cursor()
        
        # Check if model_objects table exists
        cursor.execute("""
            SELECT table_name 
            FROM information_schema.tables 
            WHERE table_schema = 'public'
        """)
        tables = cursor.fetchall()
        
        print("✅ Tables in database:")
        for table in tables:
            print(f"   - {table[0]}")
        
        # Check columns in model_objects
        cursor.execute("""
            SELECT column_name, data_type 
            FROM information_schema.columns 
            WHERE table_name = 'model_objects'
            ORDER BY ordinal_position
        """)
        columns = cursor.fetchall()
        
        if columns:
            print("\n📊 model_objects table structure:")
            for col in columns:
                print(f"   - {col[0]}: {col[1]}")
        
        cursor.close()
        conn.close()
        return True
    except Exception as e:
        print(f"❌ Error verifying tables: {e}")
        return False


def main():
    print("=" * 60)
    print("🚀 LLM Inference Engine - Database Initialization")
    print("=" * 60)
    print(f"\n📊 Database URL: {mask_db_url(DATABASE_URL)}")
    print(f"📊 Engine: {engine.url}")
    
    # Step 1: Test connection
    if not test_direct_connection():
        print("\n❌ Cannot proceed without database connection.")
        print("💡 Make sure Docker PostgreSQL is running:")
        print("   docker-compose up -d")
        sys.exit(1)
    
    # Step 2: Create tables
    if not create_tables():
        print("\n❌ Failed to create tables.")
        sys.exit(1)
    
    # Step 3: Verify tables
    if not verify_tables():
        print("\n⚠️  Tables created but verification failed.")
    
    # Success!
    print("\n" + "=" * 60)
    print("🎉 Database initialization complete!")
    print("=" * 60)
    print("\n✅ You can now:")
    print("   1. Start your FastAPI server")
    print("   2. Make inference requests")
    print("   3. Track model objects in PostgreSQL")
    print("\n💡 Next steps:")
    print("   - Import model_object_service in your backend")
    print("   - Use routes.py for FastAPI endpoints")
    print("   - Monitor model_objects table for inference tracking")


if __name__ == "__main__":
    main()
